"""Runtime owner for Memory v1 scheduler state.

The memory-config package owns parsing, categorical encodings, and decoding
rules.  This module only binds that resolved contract to scheduler lifecycle
events: policy queries, accepted chunks, and controller execution evidence.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_COMPLETION_EVENTS = frozenset({"action_completed", "chunk_completed"})
_EVENTS = frozenset({"query_selected", "chunk_accepted", *_COMPLETION_EVENTS})


@dataclasses.dataclass(frozen=True)
class MemoryPrediction:
    """Decoded output of one policy query, before its chunk is accepted."""

    query_id: int
    previous_ids: np.ndarray
    selected_ids: np.ndarray
    trace: dict[str, Any]


@dataclasses.dataclass
class _PendingChunk:
    """An accepted policy chunk awaiting controller completion evidence."""

    prediction: MemoryPrediction
    rows: tuple[int, ...]
    units_per_row: tuple[int, ...]
    baseline_completed: int
    baseline_queued: int
    is_first_chunk: bool
    completed_rows: int = 0
    chunk_completed: bool = False


class MemoryContext:
    """Keep semantic Memory v1 values and apply declared feedback events.

    ``MemoryContext`` deliberately imports ``openpi_client`` only while a
    checkpoint actually declares ``memory_config``.  Legacy schedulers can
    therefore retain their established paths even where the light client is
    not installed.
    """

    def __init__(self, spec: Any, canonical_config: Mapping[str, Any]):
        self.spec = spec
        self._canonical_config = copy.deepcopy(dict(canonical_config))
        self._field_index = {name: index for index, name in enumerate(spec.field_names)}
        self._initial_ids = np.asarray(spec.initial_ids, dtype=np.int32)
        self._ids = self._initial_ids.copy()
        self._query_id = 0
        self._accepted_chunks = 0
        self._pending: deque[_PendingChunk] = deque()
        # Keep a bounded, mutable record for every decoded query.  The trace
        # is created before a potential execute RPC so a rejected or dropped
        # query remains auditable too.
        self._traces: deque[dict[str, Any]] = deque(maxlen=64)
        self._await_observation = False
        self._last_completed: int | None = None
        self._progress_contract: dict[str, str] | None = None

        protocol = self._canonical_config.get("protocol")
        if not isinstance(protocol, Mapping):
            raise TypeError("Resolved memory_config has no protocol mapping")
        inputs = protocol.get("input")
        if not isinstance(inputs, Mapping) or not isinstance(inputs.get("infer"), Mapping):
            raise TypeError("Resolved memory_config has no protocol.input.infer mapping")
        infer_inputs = inputs["infer"]
        self._input_sources: tuple[str, ...] = tuple(
            self._input_source(infer_inputs, name) for name in self.spec.field_names
        )

        feedback = self.spec.feedback
        if not isinstance(feedback, Mapping):
            raise TypeError("Memory model spec feedback must be a mapping")
        self._completion = feedback.get("completion")
        if self._completion not in {"synchronous_rows", "wait_condition"}:
            raise ValueError(f"Unsupported Memory v1 completion mode: {self._completion!r}")
        updates = feedback.get("updates")
        if not isinstance(updates, Mapping):
            raise TypeError("Memory model spec feedback.updates must be a mapping")
        if any(not isinstance(value, Mapping) for value in updates.values()):
            raise TypeError("Memory model spec feedback updates must be mappings")
        self._updates = {str(name): dict(value) for name, value in updates.items()}
        self._validate_protocol()

    @classmethod
    def from_checkpoint_metadata(
        cls,
        metadata: Mapping[str, Any],
        *,
        robot_dim: int,
        padded_dim: int,
    ) -> MemoryContext | None:
        """Build a context only for an explicitly Memory-v1 checkpoint."""

        if "memory_config" not in metadata:
            return None
        try:
            # Keep this import local.  The runtime never imports OpenPI's
            # training stack and old checkpoints do not require this package.
            from openpi_client.memory_config import load_memory_config
        except ImportError as exc:  # pragma: no cover - environment failure
            raise RuntimeError(
                "Checkpoint declares memory_config but openpi-client is unavailable; "
                "install the light openpi_client package for this scheduler environment"
            ) from exc

        resolved = load_memory_config(metadata["memory_config"])
        resolved.validate_model_dimensions(robot_dim=robot_dim, padded_dim=padded_dim)
        return cls(
            resolved.compile_model_spec(robot_dim=robot_dim, padded_dim=padded_dim),
            resolved.to_dict(),
        )

    @staticmethod
    def _input_source(infer_inputs: Mapping[str, Any], name: str) -> str:
        value = infer_inputs.get(name)
        if not isinstance(value, Mapping) or not isinstance(value.get("source"), str):
            raise TypeError(f"Resolved memory_config infer input for {name!r} is invalid")
        return value["source"]

    def _validate_protocol(self) -> None:
        reference_inputs = [
            name
            for name, source in zip(self.spec.field_names, self._input_sources, strict=True)
            if source == "reference"
        ]
        reference_updates = [name for name, update in self._updates.items() if update.get("source") == "reference"]
        if reference_inputs or reference_updates:
            names = sorted(set(reference_inputs + reference_updates))
            raise ValueError(
                "Memory v1 reference input/feedback is an Oracle path and is disabled for ordinary inference "
                f"(fields: {', '.join(names)})"
            )

        for name, update in self._updates.items():
            if name not in self._field_index:
                raise ValueError(f"Memory feedback names unknown field {name!r}")
            event = update.get("event")
            if event not in _EVENTS:
                raise ValueError(f"Memory feedback for {name!r} has unsupported event {event!r}")
            if update.get("source") != "selected":
                raise ValueError(f"Memory feedback for {name!r} must use selected values during ordinary inference")
            if update.get("frequency") not in {"every", "first_chunk"}:
                raise ValueError(f"Memory feedback for {name!r} has unsupported frequency")
            row = update.get("row")
            if not isinstance(row, Mapping):
                raise TypeError(f"Memory feedback for {name!r} has no row selector")
            kind = row.get("kind")
            if kind not in {"query", "first", "index", "last_executed"}:
                raise ValueError(f"Memory feedback for {name!r} has unsupported row selector {kind!r}")
            if kind == "index":
                value = row.get("value")
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"Memory feedback index for {name!r} must be an integer")
                if not 0 <= value < self.spec.action_horizon:
                    raise ValueError(
                        f"Memory feedback index {value} for {name!r} is outside action horizon "
                        f"[0, {self.spec.action_horizon})"
                    )
            if self.spec.target_layout == "query" and kind != "query":
                raise ValueError(f"Query-layout memory feedback for {name!r} must select row=query")
            if self.spec.target_layout == "action_rows" and kind == "query":
                raise ValueError(f"Action-row memory feedback for {name!r} cannot select row=query")
            if kind == "last_executed" and event not in _COMPLETION_EVENTS:
                raise ValueError(f"last_executed feedback for {name!r} requires completion evidence")

    @property
    def has_fields(self) -> bool:
        return bool(self.spec.field_names)

    @property
    def execution_rows(self) -> int:
        return int(self.spec.execution_rows)

    @property
    def action_horizon(self) -> int:
        return int(self.spec.action_horizon)

    @property
    def completion(self) -> str:
        return str(self._completion)

    @property
    def waits_for_synchronous_completion(self) -> bool:
        """Whether the next observation drains an accepted memory chunk.

        A scheduler must use zero-latency geometry for this iteration when it
        asks the controller to use a zero-row ``wait_condition``.
        """

        return self._await_observation and self.completion == "synchronous_rows"

    @property
    def requires_execution_progress(self) -> bool:
        return any(update.get("event") in _COMPLETION_EVENTS for update in self._updates.values())

    def configure_execution_progress(self, controller_metadata: Mapping[str, Any]) -> None:
        """Bind completion feedback to the controller's published evidence."""

        capabilities = controller_metadata.get("capabilities") if isinstance(controller_metadata, Mapping) else None
        progress = capabilities.get("execution_progress") if isinstance(capabilities, Mapping) else None
        if progress is None:
            raise ValueError(
                "Memory completion feedback requires controller capabilities.execution_progress; "
                "the controller cannot report actual completed rows"
            )
        if not isinstance(progress, Mapping):
            raise TypeError("Controller execution_progress capability must be a mapping")
        names = {key: progress.get(key) for key in ("observation", "completed", "queued", "unit")}
        if not all(isinstance(value, str) and value for value in names.values()):
            raise ValueError(
                "Controller execution_progress capability must name observation, completed, queued, and unit"
            )
        if names["unit"] not in {"policy_rows", "control_commands"}:
            raise ValueError(
                "Memory completion feedback requires execution_progress.unit to be policy_rows or control_commands, "
                f"got {names['unit']!r}"
            )
        self._progress_contract = {key: str(value) for key, value in names.items()}

    def _progress_from_observation(self, robot_obs: Mapping[str, Any]) -> tuple[int, int] | None:
        if self._progress_contract is None:
            if self.requires_execution_progress:
                raise RuntimeError(
                    "Memory completion feedback was configured without an execution_progress controller contract"
                )
            return None
        value = robot_obs.get(self._progress_contract["observation"])
        if value is None:
            raise RuntimeError(
                "Controller observation is missing declared execution progress "
                f"{self._progress_contract['observation']!r}"
            )
        if not isinstance(value, Mapping):
            raise TypeError("Controller execution progress observation must be a mapping")
        completed = value.get(self._progress_contract["completed"])
        queued = value.get(self._progress_contract["queued"])
        if (
            isinstance(completed, bool)
            or isinstance(queued, bool)
            or not isinstance(completed, int)
            or not isinstance(queued, int)
            or completed < 0
            or queued < 0
        ):
            raise RuntimeError("Controller execution progress completed and queued must be non-negative integers")
        return completed, queued

    def input_ids(self) -> np.ndarray:
        """Return semantic IDs for this query's declared infer inputs."""

        values = self._ids.copy()
        for index, source in enumerate(self._input_sources):
            if source == "initial":
                values[index] = self._initial_ids[index]
            elif source != "cache":
                raise RuntimeError(f"Unsupported ordinary inference memory source {source!r}")
        return values

    @property
    def prediction_shape(self) -> tuple[int, int]:
        """Return the public policy-output shape for this memory schema."""

        rows = self.action_horizon if self.spec.target_layout == "action_rows" else 1
        return rows, len(self.spec.field_names)

    @property
    def requires_prediction(self) -> bool:
        """Whether this schema needs a memory field in a policy response."""

        return self.has_fields

    def add_inputs(self, policy_obs: dict[str, Any]) -> None:
        """Attach the semantic cache to a new-schema policy request.

        Encoding belongs to the checkpoint's input transform.  In particular,
        the scheduler must never synthesize dense padded-state coordinates: a
        full model and a serial model receive the same ordered categorical IDs.
        """

        if self.has_fields:
            policy_obs["memory_input_ids"] = self.input_ids()

    def decode_prediction(self, policy_result: Mapping[str, Any]) -> MemoryPrediction:
        """Read the already-decoded IDs returned by a new-schema policy.

        ``memory_prediction_ids`` survives the policy output transform while
        ``actions`` is deliberately robot-only.  The runtime therefore checks
        the public layout and categorical bounds here instead of recovering
        memory from action coordinates or re-running a representation decoder.
        """

        if not self.has_fields:
            raise RuntimeError("A no-memory schema does not request memory_prediction_ids")
        if "memory_prediction_ids" not in policy_result:
            raise ValueError("Memory v1 policy response is missing memory_prediction_ids")

        raw_selected = np.asarray(policy_result["memory_prediction_ids"])
        if raw_selected.dtype == np.bool_ or not np.issubdtype(raw_selected.dtype, np.integer):
            raise TypeError("memory_prediction_ids must contain integer categorical IDs")
        expected_shape = self.prediction_shape
        if raw_selected.shape != expected_shape:
            raise ValueError(
                "memory_prediction_ids has shape "
                f"{raw_selected.shape}; expected {expected_shape} for "
                f"{self.spec.target_layout} Memory v1 output"
            )
        selected = raw_selected.astype(np.int32, copy=True)
        for field_index, values in enumerate(self.spec.field_values):
            field_ids = selected[:, field_index]
            if np.any(field_ids < 0) or np.any(field_ids >= len(values)):
                raise ValueError(
                    "memory_prediction_ids contains an out-of-range category for "
                    f"{self.spec.field_names[field_index]!r}"
                )

        # A field configured with infer.source=initial intentionally does not
        # consume its cache.  Keep the exact request-side IDs in the trace so
        # a serial decoder can be audited against the condition it used.
        previous = self.input_ids()
        if selected.shape[1:] != (len(self.spec.field_names),):
            raise ValueError(
                f"Decoded Memory v1 fields have shape {selected.shape}; expected (*, {len(self.spec.field_names)})"
            )
        self._query_id += 1
        trace = {
            "query_id": self._query_id,
            "config_id": self.spec.config_id,
            "representation": self.spec.representation,
            "target_layout": self.spec.target_layout,
            "memory_input_ids": previous.tolist(),
            "target_references": copy.deepcopy(self._canonical_config["protocol"]["target"]["fields"]),
            "feedback_rules": copy.deepcopy(self._updates),
            "selected_rows": self._labels_for_rows(selected),
            "planned_k": None,
            "actual_k": 0,
            "accepted": False,
            "updates": [],
            "next_consumption": None,
        }
        prediction = MemoryPrediction(
            query_id=self._query_id,
            previous_ids=previous,
            selected_ids=selected,
            trace=trace,
        )
        # Query-level feedback is defined by the policy result itself.  It
        # neither waits for a robot row nor borrows completion evidence from
        # an action-row schema.  A stale result is prevented by schedulers
        # calling this only after their usual context-invalidated check.
        self._apply_event(
            "query_selected",
            prediction,
            is_first_chunk=prediction.query_id == 1,
        )
        self._traces.append(trace)
        self._log_trace(trace)
        return prediction

    def accept(
        self,
        prediction: MemoryPrediction,
        *,
        executed_rows: Sequence[int],
        commands_per_row: Sequence[int],
        robot_obs: Mapping[str, Any],
    ) -> None:
        """Record an accepted chunk and apply non-completion feedback.

        Completion-driven updates remain pending until a later ``get_obs``
        proves which controller units actually reached its observation base.
        """

        rows = tuple(int(row) for row in executed_rows)
        if len(rows) != self.spec.execution_rows:
            raise ValueError(f"Memory execution requires K={self.spec.execution_rows} rows, got {len(rows)}")
        if any(row < 0 or row >= self.spec.action_horizon for row in rows):
            raise ValueError("Executed Memory v1 row is outside the action horizon")
        if rows != tuple(sorted(rows)) or len(set(rows)) != len(rows):
            raise ValueError("Executed Memory v1 rows must be strictly increasing")
        if self.spec.target_layout == "action_rows" and prediction.selected_ids.shape[0] < self.spec.action_horizon:
            raise ValueError("Action-row memory prediction is shorter than its declared horizon")

        is_first_chunk = self._accepted_chunks == 0
        progress = self._progress_from_observation(robot_obs)
        trace = prediction.trace
        trace["planned_k"] = len(rows)
        trace["executed_rows"] = [{"model_index": row, "row_number": row + 1} for row in rows]
        trace["accepted_progress"] = None if progress is None else {"completed": progress[0], "queued": progress[1]}

        self._apply_event("chunk_accepted", prediction, is_first_chunk=is_first_chunk)
        self._accepted_chunks += 1
        trace["accepted"] = True
        self._await_observation = self.completion == "synchronous_rows"

        if self.requires_execution_progress:
            assert progress is not None and self._progress_contract is not None
            if self._progress_contract["unit"] == "policy_rows":
                units = (1,) * len(rows)
            else:
                units = tuple(int(value) for value in commands_per_row)
                if len(units) != len(rows) or any(value <= 0 for value in units):
                    raise ValueError(
                        "control_commands execution progress requires one positive command count for every policy row"
                    )
            pending = _PendingChunk(
                prediction=prediction,
                rows=rows,
                units_per_row=units,
                baseline_completed=progress[0],
                baseline_queued=progress[1],
                is_first_chunk=is_first_chunk,
            )
            self._pending.append(pending)
            self._update_next_consumption(pending)
        self._log_trace(trace)

    def observe(self, robot_obs: Mapping[str, Any]) -> None:
        """Consume actual completion evidence before building the next input."""

        self._await_observation = False
        progress = self._progress_from_observation(robot_obs)
        if progress is None:
            return
        completed, queued = progress
        if self._last_completed is not None and completed < self._last_completed:
            self.drop_pending("controller execution_progress.completed regressed")
            raise RuntimeError(
                f"Controller execution_progress.completed regressed from {self._last_completed} to {completed}"
            )
        self._last_completed = completed

        kept: deque[_PendingChunk] = deque()
        while self._pending:
            pending = self._pending.popleft()
            units_done = min(
                sum(pending.units_per_row),
                max(0, completed - pending.baseline_completed - pending.baseline_queued),
            )
            rows_done = self._completed_rows(pending.units_per_row, units_done)
            trace = pending.prediction.trace
            trace["observed_progress"] = {"completed": completed, "queued": queued}
            trace["actual_k"] = rows_done
            trace["actual_units"] = units_done

            for row_position in range(pending.completed_rows, rows_done):
                self._apply_event(
                    "action_completed",
                    pending.prediction,
                    is_first_chunk=pending.is_first_chunk,
                    last_executed=pending.rows[row_position],
                    actual_k=row_position + 1,
                )
            pending.completed_rows = rows_done
            if rows_done == len(pending.rows) and not pending.chunk_completed:
                self._apply_event(
                    "chunk_completed",
                    pending.prediction,
                    is_first_chunk=pending.is_first_chunk,
                    last_executed=pending.rows[-1],
                    actual_k=rows_done,
                )
                pending.chunk_completed = True
                trace["next_consumption"] = None
                self._log_trace(trace)
            if not pending.chunk_completed:
                self._update_next_consumption(pending)
                kept.append(pending)
        self._pending = kept

    @staticmethod
    def _completed_rows(units_per_row: Sequence[int], units_done: int) -> int:
        consumed = 0
        rows = 0
        for units in units_per_row:
            if consumed + units > units_done:
                break
            consumed += units
            rows += 1
        return rows

    def _apply_event(
        self,
        event: str,
        prediction: MemoryPrediction,
        *,
        is_first_chunk: bool,
        last_executed: int | None = None,
        actual_k: int | None = None,
    ) -> None:
        changes: list[tuple[int, int, dict[str, Any]]] = []
        for name, update in self._updates.items():
            if update.get("event") != event:
                continue
            if update.get("frequency") == "first_chunk" and not is_first_chunk:
                continue
            row = self._selected_row(update, last_executed=last_executed)
            field_index = self._field_index[name]
            value = int(prediction.selected_ids[row, field_index])
            changes.append((field_index, value, {"field": name, **self._selector_trace(update, row)}))

        if not changes:
            return
        next_ids = self._ids.copy()
        for field_index, value, _ in changes:
            next_ids[field_index] = value
        self._ids = next_ids
        update_trace = {
            "event": event,
            "actual_k": actual_k,
            "fields": {
                change[2]["field"]: {
                    **{key: value for key, value in change[2].items() if key != "field"},
                    "value": change[1],
                    "label": str(self.spec.field_values[change[0]][change[1]]),
                }
                for change in changes
            },
        }
        prediction.trace["updates"].append(update_trace)

    def _selected_row(self, update: Mapping[str, Any], *, last_executed: int | None) -> int:
        row = update["row"]
        kind = row["kind"]
        if kind == "query":
            return 0
        if kind == "first":
            return 0
        if kind == "index":
            return int(row["value"])
        if kind == "last_executed":
            if last_executed is None:
                raise RuntimeError("last_executed feedback was requested before a policy row completed")
            return last_executed
        raise RuntimeError(f"Unsupported memory row selector {kind!r}")

    @staticmethod
    def _selector_trace(update: Mapping[str, Any], row: int) -> dict[str, Any]:
        selector = update["row"]
        return {
            "selector": copy.deepcopy(dict(selector)),
            "model_index": row,
            "row_number": row + 1,
        }

    def _labels_for_rows(self, ids: np.ndarray) -> list[dict[str, Any]]:
        decoded = np.asarray(self.spec.decode_ids(ids), dtype=object)
        return [
            {
                "model_index": row,
                "row_number": row + 1,
                "values": {name: str(value) for name, value in zip(self.spec.field_names, decoded[row], strict=True)},
            }
            for row in range(decoded.shape[0])
        ]

    def _update_next_consumption(self, pending: _PendingChunk) -> None:
        next_position = pending.completed_rows
        if next_position >= len(pending.rows):
            pending.prediction.trace["next_consumption"] = None
            return
        row = pending.rows[next_position]
        pending.prediction.trace["next_consumption"] = {
            "model_index": row,
            "row_number": row + 1,
            "remaining_rows": len(pending.rows) - next_position,
            "remaining_units": sum(pending.units_per_row[next_position:]),
        }

    def apply_wait_condition(self, request: dict[str, Any]) -> None:
        """Make synchronous schemas wait for the accepted chunk before obs."""

        if self.waits_for_synchronous_completion:
            request["wait_condition"] = {"action_queue_remaining": 0}

    def set_value(self, field: str, value: int) -> None:
        if field not in self._field_index:
            raise ValueError(f"Unknown memory field {field!r}; expected {list(self.spec.field_names)}")
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Memory value must be an integer category ID")
        index = self._field_index[field]
        if not 0 <= value < len(self.spec.field_values[index]):
            raise ValueError(
                f"Invalid value {value} for {field!r}; expected 0..{len(self.spec.field_values[index]) - 1}"
            )
        self._ids[index] = value
        self.drop_pending(f"manual override of {field}")

    def reset(self) -> None:
        self._ids = self._initial_ids.copy()
        self._pending.clear()
        self._accepted_chunks = 0
        self._await_observation = False
        self._last_completed = None
        self._traces.clear()

    def drop_pending(self, reason: str) -> None:
        while self._pending:
            pending = self._pending.popleft()
            pending.prediction.trace["discarded"] = reason
            pending.prediction.trace["next_consumption"] = None
            self._log_trace(pending.prediction.trace)
        self._await_observation = False

    def discard_prediction(self, prediction: MemoryPrediction, reason: str) -> None:
        """Record a query whose action chunk was not accepted.

        ``query_selected`` feedback, if declared, has already happened.  The
        method only marks the trace and deliberately does not roll that event
        back: query-level schemas do not depend on action execution.
        """

        if prediction.trace.get("accepted"):
            raise RuntimeError("Cannot discard a Memory v1 prediction after its chunk was accepted")
        prediction.trace["discarded"] = reason
        prediction.trace["next_consumption"] = None
        self._log_trace(prediction.trace)

    def status(self) -> dict[str, Any]:
        labels = self.spec.decode_ids(self._ids)
        return {
            "config_id": self.spec.config_id,
            "representation": self.spec.representation,
            "fields": [
                {
                    "name": name,
                    "value": int(self._ids[index]),
                    "label": str(labels[index]),
                    "values": list(values),
                }
                for index, (name, values) in enumerate(zip(self.spec.field_names, self.spec.field_values, strict=True))
            ],
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "config_id": self.spec.config_id,
            "completion": self.completion,
            "execution_progress_unit": None if self._progress_contract is None else self._progress_contract["unit"],
            "traces": copy.deepcopy(list(self._traces)),
        }

    @staticmethod
    def _log_trace(trace: Mapping[str, Any]) -> None:
        logger.info("Memory v1 trace: %s", trace)
