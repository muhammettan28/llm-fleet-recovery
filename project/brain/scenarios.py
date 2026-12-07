def ip2_basic():
    return {
        "name": "ip2_basic",
        "robots": {
            "R1": {"start": (1.2, -1.0, 0.0), "role": "active"},
            "R2": {"start": (1.2, 0.4, 0.0), "role": "active"},
            "R3": {"start": (1.2, 1.8, 0.0), "role": "active"},
            "R4": {"start": (1.2, 2.8, 0.0), "role": "spare"},
        },
        "tasks": [
            {"id": "T1", "goal": (6.8, -0.8), "robot": "R1"},
            {"id": "T2", "goal": (6.8, 0.6), "robot": "R2"},
            {"id": "T3", "goal": (6.8, 2.0), "robot": "R3"},
        ],
    }


def ip2_two_waves():
    sc = ip2_basic()
    sc["name"] = "ip2_two_waves"
    sc["tasks"] += [
        {"id": "T4", "goal": (3.5, -1.2), "robot": "R1"},
        {"id": "T5", "goal": (3.5, 0.2), "robot": "R2"},
        {"id": "T6", "goal": (3.5, 1.6), "robot": "R3"},
    ]
    return sc


def ip2_cross():
    return {
        "name": "ip2_cross",
        "robots": {
            "R1": {"start": (1.5, -1.0, 0.0), "role": "active"},
            "R2": {"start": (1.5, 2.2, 0.0), "role": "active"},
            "R3": {"start": (5.0, 2.8, 0.0), "role": "active"},
            "R4": {"start": (1.2, 2.8, 0.0), "role": "spare"},
        },
        "tasks": [
            {"id": "T1", "goal": (5.5, 2.2), "robot": "R1"},
            {"id": "T2", "goal": (5.5, -1.0), "robot": "R2"},
            {"id": "T3", "goal": (7.2, 2.8), "robot": "R3"},
        ],
    }


def ip3_nofail():
    return {
        "name": "ip3_nofail",
        "robots": {
            "R1": {"start": (1.2, -1.0, 0.0), "role": "active"},
            "R2": {"start": (1.2, 0.4, 0.0), "role": "active"},
            "R3": {"start": (1.2, 1.8, 0.0), "role": "active"},
            "R4": {"start": (7.4, 2.9, 180.0), "role": "spare"},
        },
        "tasks": [
            {"id": "T1", "goal": (6.5, -0.8), "robot": "R1", "deadline_s": 45.0},
            {"id": "T2", "goal": (6.5, 0.6), "robot": "R2", "deadline_s": 90.0},
            {"id": "T3", "goal": (6.5, 2.0), "robot": "R3", "deadline_s": 90.0},
            {"id": "T4", "goal": (2.0, -0.3), "robot": "R1", "deadline_s": 90.0},
            {"id": "T5", "goal": (4.5, 0.6), "robot": "R2", "deadline_s": 90.0},
            {"id": "T6", "goal": (2.5, 2.2), "robot": "R3", "deadline_s": 90.0},
        ],
        "failures": [],
    }


def ip3_chain(t_fail: float = 8.0):
    sc = ip3_nofail()
    sc["name"] = "ip3_chain"
    sc["failures"] = [{"robot": "R1", "t": t_fail, "type": "stop"}]
    return sc


SCENARIOS = {"ip2_basic": ip2_basic, "ip2_two_waves": ip2_two_waves, "ip2_cross": ip2_cross,
             "ip3_nofail": ip3_nofail, "ip3_chain": ip3_chain}
