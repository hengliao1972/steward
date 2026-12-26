"""Identity and task capabilities advertised by one running Ego API."""

from dataclasses import dataclass
from json import JSONDecodeError
import os
import re
from uuid import uuid4

from steward.net import HttpError, call


@dataclass(frozen=True)
class EgoIdentity:
    """The robot served by this API instance and its model-facing capabilities."""

    robot_id: str
    embodiment: str
    instance: str
    skills: tuple[str, ...] = ()
    arms: tuple[str, ...] = ()
    head_recording: bool = False
    prediction: bool = False
    fixed_base: bool = False
    fixed_heading: bool = False

    @classmethod
    def create(cls, robot_id: str, embodiment: str, *, skills: tuple[str, ...] = (),
               arms: tuple[str, ...] = (), head_recording: bool = False, prediction: bool = False,
               fixed_base: bool = False, fixed_heading: bool = False) -> "EgoIdentity":
        """Assign a fresh identity to an Ego API as it starts.

        STEWARD_EGO_INSTANCE pins the instance id so an operator can restart the Ego process under
        the same console session: the host refuses tasks when the Ego API identity changes."""
        instance = os.environ.get("STEWARD_EGO_INSTANCE", "").strip() or uuid4().hex
        return cls(robot_id, embodiment, instance, skills, arms, head_recording, prediction, fixed_base,
                   fixed_heading)

    @property
    def path_prefix(self) -> str:
        """The path that binds task requests to this API instance."""
        return f"/instance/{self.instance}"

    def add_routes(self, routes: dict) -> None:
        """Expose discovery and aliases for task requests bound to this instance."""
        routes.update({(method, f"{self.path_prefix}{path}"): handler
                       for (method, path), handler in routes.items()})
        routes[("GET", "/ego/identity")] = lambda q, b: self.to_dict()

    def to_dict(self) -> dict:
        """Return the JSON fields served by GET /ego/identity."""
        return {"robotId": self.robot_id, "embodiment": self.embodiment, "instance": self.instance,
                "skills": list(self.skills), "arms": list(self.arms), "headRecording": self.head_recording,
                "prediction": self.prediction, **({"fixedBase": True} if self.fixed_base else {}),
                **({"fixedHeading": True} if self.fixed_heading else {})}

    @classmethod
    def read(cls, url: str) -> "EgoIdentity":
        """Fetch and validate the identity of the Ego API at the given URL."""
        try:
            data = call("GET", f"{url}/ego/identity", timeout=2)
        except HttpError as error:
            if error.status != 404:
                raise
            raise HttpError(502, f"Ego API at {url} has no GET /ego/identity route") from error
        except JSONDecodeError as error:
            raise HttpError(502, f"Ego API at {url} returned invalid identity JSON") from error
        if isinstance(data, dict):
            robot, body, instance = (data.get(key) for key in ("robotId", "embodiment", "instance"))
            skills, arms = data.get("skills"), data.get("arms")
            recording, prediction = data.get("headRecording"), data.get("prediction")
            fixed = data.get("fixedBase", False)
            heading = data.get("fixedHeading", False)
            if (all(isinstance(value, str) and value for value in (robot, body, instance))
                    and re.fullmatch(r"[A-Za-z0-9_-]+", instance)
                    and all(isinstance(values, list) and all(isinstance(v, str) and v for v in values)
                            for values in (skills, arms))
                    and isinstance(recording, bool) and isinstance(prediction, bool) and isinstance(fixed, bool) and isinstance(heading, bool)):
                return cls(robot, body, instance, tuple(skills), tuple(arms), recording, prediction, fixed, heading)
        raise HttpError(502, f"Ego API at {url} returned invalid identity or capabilities")


@dataclass(frozen=True)
class EgoTarget:
    """The endpoint and identity used together for the lifetime of a console turn."""

    url: str
    identity: EgoIdentity | None

    @property
    def task_url(self) -> str:
        """The API base URL for calls that must reach the identified running instance."""
        return self.url + self.identity.path_prefix if self.identity is not None else self.url
