"""Scene 000010 assignments and its expert's terminal conditions."""

from types import SimpleNamespace


DRAWER_ORDERS = (
    ("pens", "adhesives", "tools"),
    ("tools", "pens", "adhesives"),
    ("tools", "adhesives", "pens"),
    ("adhesives", "pens", "tools"),
    ("adhesives", "tools", "pens"),
)
CATEGORIES = {
    "pens": ("highlighter", "red_marker", "fine_pen", "white_marker", "ballpoint"),
    "adhesives": ("tape", "glue_stick", "glue_bottle"),
    "tools": ("stapler", "staples", "knife"),
}
DEFAULT_PROMPT = "tidy up the table"


class DrawerGoal:
    """Use the same Enclosed and Closed predicates as expert 0000–0004."""

    def __init__(self, env, scene, assets, order):
        from table_1000.experts import predicates
        from table_1000.scenes.geometry import AssetGeometry

        self.env = env
        self.scene = SimpleNamespace(OBJECTS={"cabinet": scene.OBJECTS["cabinet"]})
        self.geometry = {name: AssetGeometry.of(assets, data["asset"]) for name, data in scene.OBJECTS.items()}
        self.enclosed = predicates.Enclosed
        self.closed = predicates.Closed
        self.assignments = {
            f"cabinet.drawer{number}": CATEGORIES[category]
            for number, category in enumerate(DRAWER_ORDERS[order], 1)
        }

    def poses(self):
        return {key: value[0] for key, value in self.env.privileged()["poses"].items()}

    def joint(self, name, joint):
        return float(self.env.privileged()["joints"][name][joint][0])

    def passed(self):
        return all(self.closed(self, "cabinet", f"{drawer}.slide") for drawer in self.assignments) and all(
            self.enclosed(self, item, "cabinet", drawer)
            for drawer, items in self.assignments.items() for item in items
        )

    def details(self):
        return {
            drawer: {
                "closed": bool(self.closed(self, "cabinet", f"{drawer}.slide")),
                "items": {item: bool(self.enclosed(self, item, "cabinet", drawer)) for item in items},
            }
            for drawer, items in self.assignments.items()
        }
