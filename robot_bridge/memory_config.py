"""Resolved, dependency-light Memory v1 configuration and sample helpers."""

from __future__ import annotations

import copy
import dataclasses
import pathlib
import random
import re
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any
from typing import Dict
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import yaml


SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


class MemoryConfigError(ValueError):
    """Raised when a Memory v1 document or episode binding is invalid."""


class _NoDuplicateLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False) -> Dict[Any, Any]:
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise MemoryConfigError("YAML mapping keys must be hashable") from exc
        if duplicate:
            raise MemoryConfigError("duplicate YAML key {!r}".format(key))
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_NoDuplicateLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


@dataclasses.dataclass(frozen=True)
class EpisodeMemoryData:
    """One adapter-normalized episode.

    ``availability`` maps memory series keys to equal-length bool arrays. A
    false input uses its field initial value; a false target is masked without
    affecting robot supervision or replacing configured target validity.
    Target availability uses the source frame selected by tail=clamp.
    """

    series: Mapping[str, Sequence[Any]]
    constants: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    events: Mapping[str, int] = dataclasses.field(default_factory=dict)
    tail: Optional[Mapping[str, Any]] = None
    availability: Mapping[str, Sequence[bool]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class MemoryTrainingSample:
    """Unnormalized labels, targets, masks, and dense coordinate weights."""

    lag_draws: Mapping[str, int]
    input_ids: np.ndarray
    target_ids: np.ndarray
    target_mask: np.ndarray
    input_dense: Optional[np.ndarray]
    target_dense: Optional[np.ndarray]
    robot_targets: np.ndarray
    robot_target_mask: np.ndarray
    dense_actions: np.ndarray
    action_loss_mask: np.ndarray
    action_loss_weights: np.ndarray
    field_loss_reductions: Tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Field:
    name: str
    values: Tuple[str, ...]
    initial_id: int
    reference_kind: str
    reference_key: str

    def category_id(self, value: Any, where: str) -> int:
        if not isinstance(value, str) or value not in self.values:
            raise MemoryConfigError(
                "{} for {!r} must be one of {}, got {!r}".format(where, self.name, self.values, value)
            )
        return self.values.index(value)


@dataclasses.dataclass(frozen=True)
class MemoryModelSpec:
    """Runtime/model binding derived from one resolved configuration."""

    schema_version: int
    config_id: str
    representation: str
    field_names: Tuple[str, ...]
    field_values: Tuple[Tuple[str, ...], ...]
    initial_ids: Tuple[int, ...]
    encoding: Tuple[str, ...]
    dense_offsets: Tuple[Tuple[int, int], ...]
    robot_dim: int
    padded_dim: int
    action_horizon: int
    execution_rows: int
    target_layout: str
    loss_kind: str
    loss_weight: float
    current_condition: Optional[Mapping[str, str]]
    decoder_rules: Tuple[Mapping[str, Any], ...]
    feedback: Mapping[str, Any]

    @property
    def field_sizes(self) -> Tuple[int, ...]:
        return tuple(len(values) for values in self.field_values)

    @property
    def dense_memory_dim(self) -> int:
        return 0 if not self.dense_offsets else self.dense_offsets[-1][1] - self.robot_dim

    @property
    def initial_values(self) -> Tuple[str, ...]:
        return tuple(values[index] for values, index in zip(self.field_values, self.initial_ids))

    def encode_dense_ids(self, ids: np.ndarray) -> np.ndarray:
        """Encode categorical IDs in the declared YAML field order."""

        return _one_hot(ids, self.field_sizes)

    def decode_ids(self, ids: np.ndarray) -> np.ndarray:
        """Map ordered categorical IDs back to their declared labels."""

        ids = np.asarray(ids, dtype=np.int32)
        if ids.ndim == 0 or ids.shape[-1] != len(self.field_names):
            raise MemoryConfigError("expected {} categorical fields, got {}".format(len(self.field_names), ids.shape))
        decoded = np.empty(ids.shape, dtype=object)
        for index, values in enumerate(self.field_values):
            selected = ids[..., index]
            if np.any(selected < 0) or np.any(selected >= len(values)):
                raise MemoryConfigError("categorical ID is outside {!r}".format(self.field_names[index]))
            decoded[..., index] = np.asarray(values, dtype=object)[selected]
        return decoded

    def decode_token_logits(self, logits: np.ndarray, previous_ids: np.ndarray) -> np.ndarray:
        """Decode a serial-token query under only explicit YAML rules."""

        logits = np.asarray(logits)
        if logits.ndim != 2 or logits.shape[0] != len(self.field_names):
            raise MemoryConfigError("token logits must be (num_memory_fields, max_num_categories)")
        scores = []
        for index, size in enumerate(self.field_sizes):
            if logits.shape[1] < size:
                raise MemoryConfigError("token logits have too few values for {!r}".format(self.field_names[index]))
            scores.append(logits[index, :size])
        return self._select(scores, previous_ids)

    def decode_dense_actions(self, actions: np.ndarray, previous_ids: np.ndarray) -> np.ndarray:
        """Decode every dense action row using this single offset/vocabulary source."""

        if self.representation != "joint_dense":
            raise MemoryConfigError("decode_dense_actions is only available for joint_dense")
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] < self.padded_dim:
            raise MemoryConfigError("dense actions must have at least {} columns".format(self.padded_dim))
        result = np.zeros((len(actions), len(self.field_names)), dtype=np.int32)
        for row, action in enumerate(actions):
            result[row] = self._select([action[start:end] for start, end in self.dense_offsets], previous_ids)
        return result

    def _select(self, scores: Sequence[np.ndarray], previous_ids: np.ndarray) -> np.ndarray:
        previous = np.asarray(previous_ids, dtype=np.int32)
        if previous.shape != (len(self.field_names),):
            raise MemoryConfigError(
                "previous_ids has shape {}, expected ({},)".format(previous.shape, len(self.field_names))
            )
        selected = np.zeros_like(previous)
        for index, (score, size, rule) in enumerate(zip(scores, self.field_sizes, self.decoder_rules)):
            score = np.asarray(score, dtype=np.float64)
            if score.shape != (size,) or not np.all(np.isfinite(score)):
                raise MemoryConfigError(
                    "scores for {!r} must be finite shape ({},)".format(self.field_names[index], size)
                )
            allowed = _allowed(rule, index, previous, selected, self.field_sizes)
            selected[index] = int(allowed[np.argmax(score[allowed])])
        return selected


@dataclasses.dataclass(frozen=True)
class ResolvedMemoryConfig:
    """The implemented Memory v1 subset, held as one canonical metadata dict."""

    _data: Mapping[str, Any]
    _fields: Tuple[_Field, ...]

    @property
    def schema_version(self) -> int:
        return SCHEMA_VERSION

    @property
    def config_id(self) -> str:
        return self._data["id"]

    @property
    def field_names(self) -> Tuple[str, ...]:
        return tuple(field.name for field in self._fields)

    @property
    def field_sizes(self) -> Tuple[int, ...]:
        return tuple(len(field.values) for field in self._fields)

    @property
    def representation(self) -> str:
        return self._p["representation"]["kind"]

    @property
    def dense_memory_dim(self) -> int:
        return sum(self.field_sizes) if self.representation == "joint_dense" else 0

    @property
    def _p(self) -> Mapping[str, Any]:
        return self._data["protocol"]

    def to_dict(self) -> Dict[str, Any]:
        """Return detached checkpoint metadata, with source-only record excluded."""

        return copy.deepcopy(self._data)

    def validate_model_dimensions(self, robot_dim: int, padded_dim: int) -> None:
        self._dimensions(robot_dim, padded_dim)

    def compile_model_spec(
        self, model_config: Any = None, *, robot_dim: Optional[int] = None, padded_dim: Optional[int] = None
    ) -> MemoryModelSpec:
        """Bind existing model dimensions and derive ordered runtime helpers."""

        model_robot, model_padded = _model_dim(model_config, "robot_dim"), _model_dim(model_config, "action_dim")
        if robot_dim is None:
            robot_dim = model_robot
        elif model_robot is not None and robot_dim != model_robot:
            raise MemoryConfigError("explicit robot_dim does not match model.robot_dim")
        if padded_dim is None:
            padded_dim = model_padded
        elif model_padded is not None and padded_dim != model_padded:
            raise MemoryConfigError("explicit padded_dim does not match model.action_dim")
        horizon = _model_dim(model_config, "action_horizon")
        if horizon is not None and horizon != self._p["action"]["horizon"]:
            raise MemoryConfigError("memory_config horizon does not match model.action_horizon")
        robot_dim, padded_dim = self._dimensions(robot_dim, padded_dim)
        offsets, cursor = [], robot_dim
        if self.representation == "joint_dense":
            for size in self.field_sizes:
                offsets.append((cursor, cursor + size))
                cursor += size
        rep, feedback = self._p["representation"], self._p["feedback"]
        return MemoryModelSpec(
            schema_version=SCHEMA_VERSION,
            config_id=self.config_id,
            representation=self.representation,
            field_names=self.field_names,
            field_values=tuple(field.values for field in self._fields),
            initial_ids=tuple(field.initial_id for field in self._fields),
            encoding=tuple(rep["encoding"][field.name] for field in self._fields),
            dense_offsets=tuple(offsets),
            robot_dim=robot_dim,
            padded_dim=padded_dim,
            action_horizon=self._p["action"]["horizon"],
            execution_rows=self._p["execution"]["rows"],
            target_layout=self._p["target"]["layout"],
            loss_kind=rep["loss"]["kind"],
            loss_weight=rep["loss"]["weight"],
            current_condition=copy.deepcopy(rep.get("current_condition")),
            decoder_rules=_compile_rules(self._fields, feedback["decoders"]),
            feedback={
                "updates": copy.deepcopy(feedback["updates"]),
                "reset": feedback["reset"],
                "completion": self._p["execution"]["completion"],
            },
        )

    def make_training_sample(
        self, episode: EpisodeMemoryData, query_index: int, rng: Optional[Any] = None
    ) -> MemoryTrainingSample:
        """Build one sample without applying the model loss multiplier.

        fixed_horizon produces one weight per valid coordinate and zero for an
        invalid coordinate, leaving the model outer H average as its fixed
        denominator. valid_mean scales valid coordinates by H / valid_count.
        Availability additionally masks its addressed field row. The
        representation loss weight is applied once by the downstream loss.
        """

        if not isinstance(episode, EpisodeMemoryData):
            raise TypeError("episode must be EpisodeMemoryData")
        if not isinstance(query_index, int) or isinstance(query_index, bool) or query_index < 0:
            raise MemoryConfigError("query_index must be a non-negative integer")
        length, robot_dim = self._episode_shape(episode)
        if query_index >= length:
            raise MemoryConfigError("query_index is outside the episode")
        _, padded_dim = self._dimensions(robot_dim, None)
        lags, target, action = _draw_lags(self._p["lags"], rng), self._p["target"], self._p["action"]
        inputs = np.asarray(
            [
                self._input(field, self._p["input"]["train"][field.name], episode, query_index, lags, length)
                for field in self._fields
            ],
            dtype=np.int32,
        )
        rows = action["horizon"] if target["layout"] == "action_rows" else 1
        target_ids, target_mask = (
            np.zeros((rows, len(self._fields)), dtype=np.int32),
            np.zeros((rows, len(self._fields)), dtype=np.bool_),
        )
        for row in range(rows):
            for column, field in enumerate(self._fields):
                target_ids[row, column], target_mask[row, column] = self._target(
                    field, target["fields"][field.name], episode, query_index, row, length
                )
        robot_targets = np.asarray(
            [self._robot(episode, query_index, row, length, robot_dim) for row in range(action["horizon"])],
            dtype=np.float32,
        )
        if robot_targets.shape != (action["horizon"], robot_dim):
            raise MemoryConfigError("robot target vectors must have one shared shape")
        robot_mask = np.ones((action["horizon"],), dtype=np.bool_)
        actions, weights = (
            np.zeros((action["horizon"], padded_dim), dtype=np.float32),
            np.zeros((action["horizon"], padded_dim), dtype=np.float32),
        )
        actions[:, :robot_dim], weights[:, :robot_dim] = robot_targets, 1.0
        input_dense, target_dense = None, None
        if self.representation == "joint_dense":
            input_dense, target_dense = (
                _one_hot(inputs, self.field_sizes),
                _one_hot(target_ids, self.field_sizes, target_mask),
            )
            actions[:, robot_dim : robot_dim + self.dense_memory_dim] = target_dense
            cursor = robot_dim
            for column, field in enumerate(self._fields):
                width = len(field.values)
                weights[:, cursor : cursor + width] = _loss_weights(
                    target_mask[:, column], target["fields"][field.name]["loss_reduction"]
                )[:, None]
                cursor += width
        return MemoryTrainingSample(
            lag_draws=lags,
            input_ids=inputs,
            target_ids=target_ids,
            target_mask=target_mask,
            input_dense=input_dense,
            target_dense=target_dense,
            robot_targets=robot_targets,
            robot_target_mask=robot_mask,
            dense_actions=actions,
            action_loss_mask=weights.astype(bool),
            action_loss_weights=weights,
            field_loss_reductions=tuple(target["fields"][field.name]["loss_reduction"] for field in self._fields),
        )

    def _dimensions(self, robot_dim: Optional[int], padded_dim: Optional[int]) -> Tuple[int, int]:
        rep = self._p["representation"]
        declared_robot, declared_padded = rep.get("robot_dim"), rep.get("padded_dim")
        if robot_dim is None:
            robot_dim = declared_robot
        elif declared_robot is not None and robot_dim != declared_robot:
            raise MemoryConfigError("memory_config robot_dim does not match model/data robot_dim")
        if padded_dim is None:
            padded_dim = declared_padded
        elif declared_padded is not None and padded_dim != declared_padded:
            raise MemoryConfigError("memory_config padded_dim does not match model.action_dim")
        if robot_dim is None:
            raise MemoryConfigError("robot_dim must come from model or data")
        robot_dim = _integer(robot_dim, "robot_dim", minimum=1)
        minimum = robot_dim + self.dense_memory_dim
        padded_dim = minimum if padded_dim is None else _integer(padded_dim, "padded_dim", minimum=1)
        if padded_dim < minimum:
            raise MemoryConfigError("padded_dim cannot hold robot and dense memory coordinates")
        return robot_dim, padded_dim

    def _episode_shape(self, episode: EpisodeMemoryData) -> Tuple[int, int]:
        robot_key = self._p["action"]["robot_target"]["key"]
        if robot_key not in episode.series or not len(episode.series[robot_key]):
            raise MemoryConfigError("episode is missing a non-empty robot target series")
        first = np.asarray(episode.series[robot_key][0], dtype=np.float32)
        if first.ndim != 1 or not first.size:
            raise MemoryConfigError("robot targets must be non-empty vectors")
        length = len(episode.series[robot_key])
        series_keys = set()
        for field in self._fields:
            source = episode.series if field.reference_kind == "series" else episode.constants
            if field.reference_key not in source:
                raise MemoryConfigError("episode is missing {!r} for {!r}".format(field.reference_key, field.name))
            if field.reference_kind == "series" and len(source[field.reference_key]) != length:
                raise MemoryConfigError("memory series must have robot-series length")
            if field.reference_kind == "series":
                series_keys.add(field.reference_key)
        if not isinstance(episode.availability, Mapping):
            raise MemoryConfigError("availability must map memory series keys to bool arrays")
        for key, values in episode.availability.items():
            flags = np.asarray(values)
            if key not in series_keys or flags.dtype != np.bool_ or flags.shape != (length,):
                raise MemoryConfigError("availability must contain equal-length bool arrays for memory series keys")
        for input_spec in self._p["input"]["train"].values():
            event = input_spec.get("mask", {}).get("event")
            if event is not None and (
                not isinstance(episode.events.get(event), int) or not 0 <= episode.events[event] <= length
            ):
                raise MemoryConfigError("input mask event must be an episode boundary")
        return length, int(first.size)

    def _input(
        self,
        field: _Field,
        spec: Mapping[str, Any],
        episode: EpisodeMemoryData,
        query: int,
        lags: Mapping[str, int],
        length: int,
    ) -> int:
        if spec["source"] == "initial":
            return field.initial_id
        index = _index(spec["time"], query, 0, lags)
        if index < 0:
            return field.initial_id
        if field.reference_kind == "series" and (index > query or index >= length):
            raise MemoryConfigError("train input cannot read a future reference")
        mask = spec["mask"]
        if mask["kind"] == "episode_first_frame" and index == 0:
            return field.initial_id
        if mask["kind"] == "before_event" and index < episode.events[mask["event"]]:
            return field.initial_id
        if field.reference_kind == "series" and not _available(episode, field.reference_key, index):
            return field.initial_id
        value = (
            episode.constants[field.reference_key]
            if field.reference_kind == "constant"
            else episode.series[field.reference_key][index]
        )
        return field.category_id(value, "train input")

    def _target(
        self, field: _Field, spec: Mapping[str, Any], episode: EpisodeMemoryData, query: int, row: int, length: int
    ) -> Tuple[int, bool]:
        index = _index(spec, query, row, {})
        validity = spec.get("validity")
        valid = validity is None or all(0 <= _index(time, query, row, {}) < length for time in validity["times"])
        index = min(index, length - 1)
        if field.reference_kind == "series":
            valid = valid and _available(episode, field.reference_key, index)
        if not valid:
            return 0, False
        value = (
            episode.constants[field.reference_key]
            if field.reference_kind == "constant"
            else episode.series[field.reference_key][index]
        )
        return field.category_id(value, "target"), True

    def _robot(self, episode: EpisodeMemoryData, query: int, row: int, length: int, robot_dim: int) -> np.ndarray:
        time = self._p["action"]["robot_target"]["time"]
        value = np.asarray(
            episode.series[self._p["action"]["robot_target"]["key"]][min(_index(time, query, row, {}), length - 1)],
            dtype=np.float32,
        )
        if value.shape != (robot_dim,):
            raise MemoryConfigError("robot target vectors must have one shared shape")
        return value


def load_memory_config(path_or_mapping: Union[str, pathlib.Path, Mapping[str, Any]]) -> ResolvedMemoryConfig:
    """Load a YAML document or mapping and reject unsupported V1 paths loudly."""

    if isinstance(path_or_mapping, (str, pathlib.Path)):
        try:
            payload = yaml.load(pathlib.Path(path_or_mapping).read_text(encoding="utf-8"), Loader=_NoDuplicateLoader)
        except OSError as exc:
            raise MemoryConfigError("unable to read memory config") from exc
        except MemoryConfigError:
            raise
        except yaml.YAMLError as exc:
            raise MemoryConfigError("invalid memory config YAML") from exc
    elif isinstance(path_or_mapping, Mapping):
        payload = copy.deepcopy(dict(path_or_mapping))
    else:
        raise TypeError("load_memory_config expects a YAML path or mapping")
    root = _checked(payload, "memory_config", {"schema_version", "id", "memory", "protocol"}, {"record"})
    if root["schema_version"] != SCHEMA_VERSION:
        raise MemoryConfigError("only schema_version={} is supported".format(SCHEMA_VERSION))
    fields, field_data = [], []
    for index, raw in enumerate(_sequence(root["memory"], "memory")):
        raw = _checked(raw, "memory[{}]".format(index), {"name", "domain", "initial", "reference"}, {"description"})
        domain = _mapping(raw["domain"], "memory domain")
        if domain.get("kind") != "categorical":
            raise MemoryConfigError("v1 implements categorical fields only")
        domain = _checked(domain, "memory domain", {"kind", "values"})
        values = tuple(_string(value, "categorical value") for value in _sequence(domain["values"], "domain.values"))
        if not values or len(set(values)) != len(values):
            raise MemoryConfigError("categorical values must be non-empty and unique")
        reference = _checked(raw["reference"], "memory reference", {"kind", "key"})
        if reference["kind"] not in {"series", "constant"}:
            raise MemoryConfigError("memory reference.kind must be series or constant")
        name, initial = _identifier(raw["name"], "field name"), _string(raw["initial"], "field initial")
        if initial not in values:
            raise MemoryConfigError("field initial must be in its categorical values")
        item = {
            "name": name,
            "domain": {"kind": "categorical", "values": list(values)},
            "initial": initial,
            "reference": {"kind": reference["kind"], "key": _identifier(reference["key"], "reference key")},
        }
        if "description" in raw:
            item["description"] = _string(raw["description"], "description")
        fields.append(_Field(name, values, values.index(initial), reference["kind"], item["reference"]["key"]))
        field_data.append(item)
    fields, names = tuple(fields), tuple(field.name for field in fields)
    if len(set(names)) != len(names):
        raise MemoryConfigError("memory field names must be unique")
    protocol = _checked(
        root["protocol"],
        "protocol",
        {"lags", "input", "target", "representation", "action", "execution", "feedback"},
    )
    lags = _parse_lags(protocol["lags"])
    inputs = _parse_inputs(protocol["input"], names, lags)
    target = _parse_target(protocol["target"], names)
    representation = _parse_representation(protocol["representation"], fields, target["layout"])
    action = _parse_action(protocol["action"])
    execution = _parse_execution(protocol["execution"], action["horizon"])
    feedback = _parse_feedback(protocol["feedback"], fields, target["layout"], action["horizon"])
    if representation["kind"] == "joint_dense" and target["layout"] != "action_rows":
        raise MemoryConfigError("joint_dense requires action_rows targets")
    if representation["kind"] == "serial_token" and target["layout"] != "query":
        raise MemoryConfigError("serial_token requires query targets")
    minimum = representation.get("robot_dim", 0) + (
        sum(len(field.values) for field in fields) if representation["kind"] == "joint_dense" else 0
    )
    if representation.get("padded_dim") is not None and representation["padded_dim"] < minimum:
        raise MemoryConfigError("padded_dim cannot hold declared dimensions")
    return ResolvedMemoryConfig(
        {
            "schema_version": SCHEMA_VERSION,
            "id": _identifier(root["id"], "memory_config.id"),
            "memory": field_data,
            "protocol": {
                "lags": lags,
                "input": inputs,
                "target": target,
                "representation": representation,
                "action": action,
                "execution": execution,
                "feedback": feedback,
            },
        },
        fields,
    )


def _parse_lags(value: Any) -> Dict[str, Dict[str, int]]:
    result = {}
    for name, bounds in _mapping(value, "protocol.lags").items():
        name, bounds = _identifier(name, "lag name"), _checked(bounds, "lag", {"min", "max"})
        low, high = _integer(bounds["min"], "lag min", minimum=0), _integer(bounds["max"], "lag max", minimum=0)
        if low > high:
            raise MemoryConfigError("lag min cannot exceed max")
        result[name] = {"min": low, "max": high}
    return result


def _parse_inputs(value: Any, names: Tuple[str, ...], lags: Mapping[str, Mapping[str, int]]) -> Dict[str, Any]:
    value = _checked(value, "protocol.input", {"train", "infer"})
    result = {}
    for stage in ("train", "infer"):
        stage_values = _named(_mapping(value[stage], "input " + stage), names, "input " + stage)
        result[stage] = {}
        for name in names:
            raw = _mapping(stage_values[name], "input")
            source = raw.get("source", "reference" if stage == "train" else None)
            if source in {"initial", "cache"}:
                if stage == "train" and source != "initial":
                    raise MemoryConfigError("train input.source must be reference or initial")
                _checked(raw, "input", {"source"})
                result[stage][name] = {"source": source}
                continue
            if source != "reference":
                raise MemoryConfigError("input.source is unsupported")
            raw = _checked(raw, "input", {"time"}, {"source", "mask"} if stage == "train" else {"source"})
            time = _time(raw["time"], "input time", lag=stage == "train")
            if time["stride"] != 0:
                raise MemoryConfigError("input time.stride must be 0")
            if stage == "train":
                lag_name, minimum = time.get("lag"), 0
                if lag_name is not None:
                    if lag_name not in lags:
                        raise MemoryConfigError("input lag is undeclared")
                    minimum = lags[lag_name]["min"]
                if time["offset"] > minimum:
                    raise MemoryConfigError("train input cannot read future")
                mask = _checked(raw.get("mask"), "input mask", {"kind"}, {"event"})
                if mask["kind"] not in {"none", "episode_first_frame", "before_event"}:
                    raise MemoryConfigError("input mask.kind is unsupported")
                if mask["kind"] == "before_event":
                    mask = {"kind": "before_event", "event": _identifier(mask.get("event"), "mask event")}
                elif "event" in mask:
                    raise MemoryConfigError("only before_event accepts mask.event")
                result[stage][name] = {"source": "reference", "time": time, "mask": mask}
            else:
                if time["offset"] > 0:
                    raise MemoryConfigError("infer input cannot read future")
                result[stage][name] = {"source": "reference", "time": time}
    return result


def _parse_target(value: Any, names: Tuple[str, ...]) -> Dict[str, Any]:
    value = _checked(value, "protocol.target", {"layout", "fields"})
    if value["layout"] not in {"action_rows", "query"}:
        raise MemoryConfigError("target.layout is unsupported")
    fields = {}
    for name, raw in _named(_mapping(value["fields"], "target fields"), names, "target fields").items():
        raw = _checked(raw, "target field", {"anchor", "offset", "stride"}, {"validity", "loss_reduction"})
        item = _time({key: raw[key] for key in ("anchor", "offset", "stride")}, "target time", target=True)
        reduction = raw.get("loss_reduction", "valid_mean")
        if reduction not in {"fixed_horizon", "valid_mean"}:
            raise MemoryConfigError("target loss_reduction is unsupported")
        item["loss_reduction"] = reduction
        if "validity" in raw:
            validity = _checked(raw["validity"], "target validity", {"kind", "times"})
            if validity["kind"] != "all_in_bounds":
                raise MemoryConfigError("target validity.kind must be all_in_bounds")
            times = [
                _time(time, "validity time", target=True) for time in _sequence(validity["times"], "validity times")
            ]
            if not times:
                raise MemoryConfigError("validity times must not be empty")
            item["validity"] = {"kind": "all_in_bounds", "times": times}
        fields[name] = item
    return {"layout": value["layout"], "fields": fields}


def _parse_representation(value: Any, fields: Tuple[_Field, ...], layout: str) -> Dict[str, Any]:
    value = _checked(
        value,
        "representation",
        {"kind", "encoding", "normalization", "loss"},
        {"robot_dim", "padded_dim", "current_condition"},
    )
    kind = value["kind"]
    if kind not in {"joint_dense", "serial_token"}:
        raise MemoryConfigError("v1 implements joint_dense and serial_token only")
    expected_encoding, expected_loss = (
        ("one_hot", "joint_action") if kind == "joint_dense" else ("token", "cross_entropy")
    )
    encoding = _named(_mapping(value["encoding"], "encoding"), tuple(field.name for field in fields), "encoding")
    if any(encoding[name] != expected_encoding for name in encoding):
        raise MemoryConfigError("representation encoding does not match representation kind")
    if value["normalization"] != "model_config":
        raise MemoryConfigError("only normalization=model_config is supported")
    loss = _checked(value["loss"], "loss", {"kind", "weight"})
    if loss["kind"] != expected_loss:
        raise MemoryConfigError("representation loss.kind is invalid")
    result = {
        "kind": kind,
        "encoding": dict(encoding),
        "normalization": "model_config",
        "loss": {"kind": expected_loss, "weight": _number(loss["weight"], "loss weight", positive=True)},
    }
    for name in ("robot_dim", "padded_dim"):
        if name in value:
            result[name] = _integer(value[name], name, minimum=1)
    if kind == "serial_token":
        current = _checked(value.get("current_condition"), "current_condition", {"train", "infer"})
        if set(current.values()) - {"reference", "selected"}:
            raise MemoryConfigError("current_condition values are unsupported")
        result["current_condition"] = dict(current)
    elif "current_condition" in value:
        raise MemoryConfigError("current_condition is only valid for serial_token")
    if kind == "serial_token" and not fields:
        raise MemoryConfigError("memory=[] uses joint_dense")
    return result


def _parse_action(value: Any) -> Dict[str, Any]:
    value = _checked(value, "action", {"horizon", "robot_target", "boundary", "tail"})
    target, boundary = (
        _checked(value["robot_target"], "robot_target", {"key", "time"}),
        _checked(value["boundary"], "boundary", {"kind"}),
    )
    if boundary["kind"] != "preserve" or value["tail"] != "clamp":
        raise MemoryConfigError("v1 action supports boundary=preserve and tail=clamp")
    return {
        "horizon": _integer(value["horizon"], "action horizon", minimum=1),
        "robot_target": {
            "key": _identifier(target["key"], "robot target key"),
            "time": _time(target["time"], "robot target time", target=True),
        },
        "boundary": {"kind": "preserve"},
        "tail": "clamp",
    }


def _parse_execution(value: Any, horizon: int) -> Dict[str, Any]:
    value = _checked(value, "execution", {"rows", "completion"})
    rows = _integer(value["rows"], "execution rows", minimum=1)
    if rows > horizon or value["completion"] not in {"synchronous_rows", "wait_condition"}:
        raise MemoryConfigError("execution settings are unsupported")
    return {"rows": rows, "completion": value["completion"]}


def _parse_feedback(value: Any, fields: Tuple[_Field, ...], layout: str, horizon: int) -> Dict[str, Any]:
    value = _checked(value, "feedback", {"decoders", "updates", "reset"})
    if value["reset"] != "episode_started":
        raise MemoryConfigError("feedback.reset must be episode_started")
    names, indexed = tuple(field.name for field in fields), {field.name: index for index, field in enumerate(fields)}
    raw_decoders = _mapping(value["decoders"], "decoders")
    if set(raw_decoders) - set(names) or set(_mapping(value["updates"], "updates")) - set(names):
        raise MemoryConfigError("feedback has an unknown field")
    decoders = {
        field.name: _decoder(raw_decoders.get(field.name, {"kind": "argmax"}), field, fields, indexed)
        for field in fields
    }
    updates = {}
    for name, raw in _mapping(value["updates"], "updates").items():
        raw = _checked(raw, "feedback update", {"source", "event", "row", "frequency"}, {"time"})
        if raw["source"] not in {"selected", "reference"} or raw["frequency"] not in {"every", "first_chunk"}:
            raise MemoryConfigError("feedback update source or frequency is unsupported")
        row = _checked(raw["row"], "feedback update row", {"kind"}, {"value"})
        if row["kind"] == "index":
            row = {"kind": "index", "value": _integer(row.get("value"), "feedback row value", minimum=0)}
            if row["value"] >= horizon:
                raise MemoryConfigError("feedback row value must be less than action.horizon")
        elif row["kind"] in {"query", "first", "last_executed"}:
            row = {"kind": row["kind"]}
        else:
            raise MemoryConfigError("feedback update row.kind is unsupported")
        if (layout == "query") != (row["kind"] == "query"):
            raise MemoryConfigError("feedback update row conflicts with target layout")
        item = {
            "source": raw["source"],
            "event": _string(raw["event"], "feedback event"),
            "row": row,
            "frequency": raw["frequency"],
        }
        if raw["source"] == "reference":
            item["time"] = _time(raw.get("time"), "feedback reference time")
        elif "time" in raw:
            raise MemoryConfigError("selected feedback update cannot have time")
        updates[name] = item
    return {"decoders": decoders, "updates": updates, "reset": "episode_started"}


def _decoder(value: Any, field: _Field, fields: Tuple[_Field, ...], indexes: Mapping[str, int]) -> Dict[str, Any]:
    value, where = _mapping(value, "decoder"), "decoder {!r}".format(field.name)
    kind = value.get("kind")
    if kind == "argmax":
        _checked(value, where, {"kind"})
        return {"kind": "argmax"}
    if kind == "ordered_step":
        return {
            "kind": "ordered_step",
            "max_advance": _integer(_checked(value, where, {"kind", "max_advance"})["max_advance"], where, minimum=0),
        }
    if kind == "latch_category":
        unlocked = _string(_checked(value, where, {"kind", "unlocked"})["unlocked"], where)
        field.category_id(unlocked, where)
        return {"kind": kind, "unlocked": unlocked}
    value = _checked(value, where, {"kind", "cases", "otherwise"})
    if kind != "conditional" or not _sequence(value["cases"], where + " cases"):
        raise MemoryConfigError(where + " kind is unsupported")
    cases = []
    for case in value["cases"]:
        case = _checked(case, where + " case", {"when", "allow"})
        when = _checked(case["when"], where + " when", {"previous", "selected"})
        normalized = {}
        for source in ("previous", "selected"):
            normalized[source] = {}
            for name, label in _mapping(when[source], where + " condition").items():
                if name not in indexes or (source == "selected" and indexes[name] >= indexes[field.name]):
                    raise MemoryConfigError(where + " has an invalid condition field")
                fields[indexes[name]].category_id(label, where)
                normalized[source][name] = label
        cases.append({"when": normalized, "allow": _allowed_labels(case["allow"], field, where)})
    return {"kind": "conditional", "cases": cases, "otherwise": _allowed_labels(value["otherwise"], field, where)}


def _allowed_labels(value: Any, field: _Field, where: str) -> list:
    values = [_string(item, where) for item in _sequence(value, where)]
    if not values or len(set(values)) != len(values):
        raise MemoryConfigError(where + " labels must be non-empty and unique")
    for item in values:
        field.category_id(item, where)
    return values


def _time(value: Any, where: str, *, lag: bool = False, target: bool = False) -> Dict[str, Any]:
    value = _checked(value, where, {"anchor", "offset", "stride"}, {"lag"})
    if value["anchor"] not in {"query", "episode_start"}:
        raise MemoryConfigError(where + " anchor is unsupported")
    offset, stride = _integer(value["offset"], where + " offset"), _integer(value["stride"], where + " stride")
    if (target and offset < 0) or stride not in {0, 1}:
        raise MemoryConfigError(where + " offset or stride is unsupported")
    result = {"anchor": value["anchor"], "offset": offset, "stride": stride}
    if "lag" in value:
        if not lag:
            raise MemoryConfigError(where + " does not allow lag")
        result["lag"] = _identifier(value["lag"], where + " lag")
    return result


def _compile_rules(fields: Tuple[_Field, ...], rules: Mapping[str, Mapping[str, Any]]) -> Tuple[Mapping[str, Any], ...]:
    indexes, result = {field.name: index for index, field in enumerate(fields)}, []
    for field in fields:
        rule = rules[field.name]
        if rule["kind"] == "argmax":
            result.append(rule)
        elif rule["kind"] == "ordered_step":
            result.append(dict(rule))
        elif rule["kind"] == "latch_category":
            result.append({"kind": rule["kind"], "unlocked": field.category_id(rule["unlocked"], field.name)})
        else:
            cases = []
            for case in rule["cases"]:
                cases.append(
                    {
                        source: {
                            indexes[name]: fields[indexes[name]].category_id(label, name)
                            for name, label in case["when"][source].items()
                        }
                        for source in ("previous", "selected")
                    }
                )
                cases[-1]["allow"] = [field.category_id(label, field.name) for label in case["allow"]]
            result.append(
                {
                    "kind": "conditional",
                    "cases": cases,
                    "otherwise": [field.category_id(label, field.name) for label in rule["otherwise"]],
                }
            )
    return tuple(result)


def _allowed(
    rule: Mapping[str, Any], index: int, previous: np.ndarray, selected: np.ndarray, sizes: Tuple[int, ...]
) -> np.ndarray:
    size, prior = sizes[index], int(previous[index])
    if not 0 <= prior < size:
        raise MemoryConfigError("previous categorical ID is out of range")
    if rule["kind"] == "argmax":
        return np.arange(size, dtype=np.int32)
    if rule["kind"] == "ordered_step":
        return np.arange(prior, min(size - 1, prior + rule["max_advance"]) + 1, dtype=np.int32)
    if rule["kind"] == "latch_category":
        return np.arange(size, dtype=np.int32) if prior == rule["unlocked"] else np.asarray([prior], dtype=np.int32)
    for case in rule["cases"]:
        if all(previous[key] == value for key, value in case["previous"].items()) and all(
            selected[key] == value for key, value in case["selected"].items()
        ):
            return np.asarray(case["allow"], dtype=np.int32)
    return np.asarray(rule["otherwise"], dtype=np.int32)


def _available(episode: EpisodeMemoryData, key: str, index: int) -> bool:
    flags = episode.availability.get(key)
    return flags is None or bool(flags[index])


def _one_hot(ids: np.ndarray, sizes: Tuple[int, ...], valid: Optional[np.ndarray] = None) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int32)
    if ids.ndim == 0 or ids.shape[-1] != len(sizes):
        raise MemoryConfigError("categorical IDs have the wrong field shape")
    if valid is not None and np.asarray(valid).shape != ids.shape:
        raise MemoryConfigError("categorical validity has the wrong field shape")
    result, cursor = np.zeros(ids.shape[:-1] + (sum(sizes),), dtype=np.float32), 0
    for index, size in enumerate(sizes):
        selected = ids[..., index]
        if np.any(selected < 0) or np.any(selected >= size):
            raise MemoryConfigError("categorical ID is out of range")
        result[..., cursor : cursor + size] = np.eye(size, dtype=np.float32)[selected]
        if valid is not None:
            result[..., cursor : cursor + size] *= np.asarray(valid, dtype=np.bool_)[..., index, None]
        cursor += size
    return result


def _loss_weights(mask: np.ndarray, reduction: str) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.bool_)
    if reduction == "fixed_horizon":
        return mask.astype(np.float32)
    count = int(mask.sum())
    return np.zeros(mask.shape, dtype=np.float32) if not count else mask.astype(np.float32) * len(mask) / count


def _draw_lags(lags: Mapping[str, Mapping[str, int]], rng: Optional[Any]) -> Dict[str, int]:
    rng, result = random.Random() if rng is None else rng, {}
    for name, bounds in lags.items():
        if isinstance(rng, random.Random):
            result[name] = rng.randint(bounds["min"], bounds["max"])
        elif hasattr(rng, "integers"):
            result[name] = int(rng.integers(bounds["min"], bounds["max"] + 1))
        elif hasattr(rng, "randint"):
            result[name] = int(rng.randint(bounds["min"], bounds["max"] + 1))
        else:
            raise TypeError("rng must provide randint() or integers()")
    return result


def _index(time: Mapping[str, Any], query: int, row: int, lags: Mapping[str, int]) -> int:
    return (
        (query if time["anchor"] == "query" else 0)
        + time["offset"]
        + row * time["stride"]
        - lags.get(time.get("lag"), 0)
    )


def _model_dim(model: Any, name: str) -> Optional[int]:
    return (
        None
        if model is None or getattr(model, name, None) is None
        else _integer(getattr(model, name), "model " + name, minimum=1)
    )


def _checked(value: Any, where: str, required: set, optional: set = set()) -> Mapping[str, Any]:
    value = _mapping(value, where)
    missing, extra = required - set(value), set(value) - required - optional
    if missing or extra:
        raise MemoryConfigError("{} has missing={} extra={}".format(where, sorted(missing), sorted(extra)))
    return value


def _named(value: Mapping[str, Any], names: Tuple[str, ...], where: str) -> Mapping[str, Any]:
    missing, extra = set(names) - set(value), set(value) - set(names)
    if missing or extra:
        raise MemoryConfigError("{} has missing={} extra={}".format(where, sorted(missing), sorted(extra)))
    return value


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MemoryConfigError(where + " must be a mapping")
    return value


def _sequence(value: Any, where: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise MemoryConfigError(where + " must be a sequence")
    return value


def _identifier(value: Any, where: str) -> str:
    value = _string(value, where)
    if not _IDENTIFIER.fullmatch(value):
        raise MemoryConfigError(where + " must be an identifier")
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise MemoryConfigError(where + " must be a non-empty string")
    return value


def _integer(value: Any, where: str, minimum: Optional[int] = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or minimum is not None and value < minimum:
        raise MemoryConfigError(where + " must be an integer in range")
    return value


def _number(value: Any, where: str, positive: bool = False) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not np.isfinite(value)
        or positive
        and value <= 0
    ):
        raise MemoryConfigError(where + " must be a finite number")
    return float(value)
