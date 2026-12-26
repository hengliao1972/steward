"""Offline examples of Bridge and Lite body packets and rejected inputs."""

import json
import unittest

from research_robot import sanitize_objects, sanitize_robot


class ResearchRobot(unittest.TestCase):
    def test_bridge_mobile_panda(self):
        robot = {
            "stamp": 0.0,
            "joints": {
                "lift": 0.8, "reach": 0.24, "wrist_roll": 0.1, "wrist_pitch": 0, "wrist_yaw": 0,
                "mobilebase0_joint_torso_height": -1.2e-9,
                "robot0_joint7": 0.3, "robot0_joint1": -0.9,
                "gripper0_right_finger_joint1": 0.02, "gripper0_right_finger_joint2": -0.02,
            },
            "grippers": {"gripper": {"state": None, "holding": False, "fingerQpos": [0.02, -0.02]}},
            "odometry": {"x": 1, "y": -0.4, "yaw": 0.03, "sigma": {"pos": 0, "yaw": 0}},
            "tcp": {"p": [1.2, -0.6, 0.8], "q": [1, 0, 0, 0]},
        }
        packet = json.dumps(robot)
        self.assertEqual(json.dumps(sanitize_robot(packet)), packet)

    def test_lite_single_arm_unknown_holding_and_no_orientation(self):
        robot = {
            "joints": {"robot0_joint2": -1, "gripper0_finger_joint1": 0.03, "gripper0_finger_joint2": -0.03},
            "grippers": {"gripper": {"state": "closed", "holding": None}},
            "tcp": {"p": [0.4, -0.2, 0.1]},
        }
        self.assertEqual(sanitize_robot(json.dumps(robot)), robot)

    def test_lite_dual_arm_preserves_distinct_aliases(self):
        robot = {
            "joints": {"L_joint1": 0.4, "R_joint6": -0.3, "fl_joint1": 0.4, "fr_joint6": -0.3, "fr_joint8": 0.01},
            "grippers": {
                "L_link6": {"state": "closed", "holding": True, "openingM": 0.02, "holdingHandle": False},
                "R_link6": {"state": "open", "holding": False, "value": 1, "driveValue": 0.95},
            },
            "tcp_left": {"p": [0, 0.1, 0.2]},
            "tcp_right": {"p": [0, -0.1, 0.2]},
        }
        self.assertEqual(sanitize_robot(json.dumps(robot)), robot)

    def test_no_objects_metadata_or_arbitrary_nested_keys(self):
        robot = {
            "episode": 1, "identity": "secret", "native_objects_json": "[1]", "score": 1,
            "joints": {"lift": 0.9, "object_1": 8, "robot0_joint99": 10, "robot0_joint1": {"id": 2}},
            "grippers": {
                "gripper": {"state": "secret", "holding": "piece", "objectId": 11, "fingerQpos": [0, True]},
                "private": {"holding": True},
            },
            "tcp": {"p": [1, 2, 3, 4], "q": [0, 0, 1, "0"], "metadata": {"p": [1, 2, 3]}},
            "odometry": {"x": True, "y": 0, "yaw": "0", "sigma": {"pos": 0, "hidden": 7}},
        }
        expected = {"joints": {"lift": 0.9}, "odometry": {"y": 0, "sigma": {"pos": 0}}}
        self.assertEqual(sanitize_robot(json.dumps(robot)), expected)

    def test_bad_or_empty_packets(self):
        for bad in (
            None, b'{"stamp":1}', "", "null", "{}", '[{"stamp":1}]', '{"episode":42}',
            '{"stamp":true,"joints":[],"tcp":{"p":[0,0]},"grippers":{"gripper":{"holding":1}}}',
            '{"stamp":0} {"stamp":1}', '{"stamp":0,"stamp":1}',
            r'{"stamp":0,"hidden":{"x":1,"\u0078":2}}',
            '{"stamp":NaN}', '{"stamp":0,"extra":Infinity}', '{"stamp":-1e900}',
            '{"stamp":' + "9" * 500 + "}",
            '{"stamp":1,"extra":' + "[" * 30 + "0" + "]" * 30 + "}",
            '{"stamp":1,"extra":"' + "测" * 25000 + '"}',
        ):
            with self.subTest(value=str(bad)[:60]), self.assertRaises(ValueError):
                sanitize_robot(bad)


class ResearchObjects(unittest.TestCase):
    def test_native_geometry_in_original_order(self):
        self.assertEqual(sanitize_objects("[]"), [])
        objects = [
            {
                "id": "e:4", "category": "plate", "categoryConfidence": 0.8,
                "position": [0.6, -0.2, 0.1], "yawDeg": -1.2, "uncertaintyM": 0.01,
                "sizeM": [0.2, 0.2, 0.05], "extentM": [0.2, 0.2, 0.05],
                "topM": 0.125, "bottomM": 0.075, "rimM": 0.124, "interiorZM": 0.08,
                "on": "e:1", "existence": 0.9, "lastSeenAgoS": 0.2, "color": "beige",
            },
            {"id": "e:1", "category": "electric_screwdriver", "color": None, "on": None},
        ]
        packet = json.dumps(objects)
        self.assertEqual(json.dumps(sanitize_objects(packet)), packet)

    def test_drop_nonpublic_fields_and_bad_shapes(self):
        item = {
            "id": "e:2", "color": "gray", "category": "toy_airplane", "position": [1, 2, 3],
            "categories": {"unknown": 0.4}, "sizeM": [0.1, 0.2, False], "extentM": {"secret": 1},
            "on": "sim:42", "prompts": ["raw"], "label": "raw", "affordances": ["x"],
            "spatialContext": {"scene": 2}, "simulator_state": 10, "ground_truth": True,
        }
        other = {"id": "e:99", "category": "private_token", "color": "hidden", "position": [1, 2, 3, 4]}
        self.assertEqual(sanitize_objects(json.dumps([item, other])), [
            {"id": "e:2", "color": "gray", "category": "toy_airplane", "position": [1, 2, 3]}, {"id": "e:99"}
        ])

    def test_reject_invalid_or_ambiguous_snapshots(self):
        for bad in (
            "{}", "null", "[null]", '[{"id":"sim:1"}]', '[{"id":"e:1"},{}]',
            '[{"id":"e:1"},{"id":"e:1"}]', '[{"id":"e:1","id":"e:2"}]',
            '[{"id":"e:1","topM":1e900}]', '[{"id":"e:1","category":"x"}] []',
            json.dumps([{"id": f"e:{i}"} for i in range(513)]),
            json.dumps([{"id": "e:1", "notes": "x" * (256 * 1024)}]),
        ):
            with self.subTest(value=bad[:60]), self.assertRaises(ValueError):
                sanitize_objects(bad)
