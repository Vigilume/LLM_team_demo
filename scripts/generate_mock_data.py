"""
Mock surveillance event generator (schema v0.1).

Creates one simulated day of events + an exact ground-truth file.
Usage:  python generate_mock_data.py [--seed 42] [--scale 1.5] [--noisy]
Output: events.json, ground_truth.json  (in the current folder)
"""
import json, random, argparse
from datetime import datetime, timedelta, timezone

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--scale", type=float, default=1.5, help="multiplies normal traffic")
ap.add_argument("--noisy", action="store_true", help="vaguer captions, lower confidence")
args = ap.parse_args()
r = random.Random(args.seed)

# ---------------- site configuration ----------------
TZ = timezone(timedelta(hours=3))
DAY = datetime(2026, 10, 8, tzinfo=TZ)          # a Thursday
OFFICE = (8, 17)                                 # office hours 08:00-17:00
CAMERAS = {"cam1": "entrance", "cam2": "parking", "cam3": "lobby", "cam4": "restricted"}
ZONE_TYPE = {"entrance": "public", "parking": "public", "lobby": "public", "restricted": "restricted"}
EVENT_TYPES = {"person_enter", "person_exit", "zone_intrusion", "loitering", "abandoned_object",
               "vehicle_parked", "illegal_parking", "fight", "fall", "crowd"}
REQUIRED = ["event_id", "start_time", "camera_id", "zone", "event_type", "object_type",
            "confidence", "caption", "source"]

def T(h, m=0, s=0): return DAY + timedelta(hours=h, minutes=m, seconds=s)
def rand_in_hour(h): return DAY + timedelta(hours=h, seconds=r.randint(0, 3599))

# ---------------- caption helpers ----------------
COLORS = ["black", "blue", "grey", "red", "green", "brown", "white", "beige"]
GARMENTS = ["jacket", "shirt", "hoodie", "coat", "sweater"]
EXTRAS = ["", "", " carrying a backpack", " holding a phone", " carrying a laptop bag", " holding a coffee cup"]
CARS = ["sedan", "SUV", "hatchback", "van", "pickup truck"]

def person():
    who = r.choice(["a man", "a woman", "a person"])
    return f"{who} in a {r.choice(COLORS)} {r.choice(GARMENTS)}{r.choice(EXTRAS)}"

def cap(s): return s[0].upper() + s[1:]
VAGUE = {"person_enter": "Someone is moving near the entrance.",
         "person_exit": "A figure is leaving the area.",
         "vehicle_parked": "A vehicle is stopped in the parking area."}

# ---------------- event store ----------------
events, tags, track = [], {}, {c: 0 for c in CAMERAS}

def add(etype, cam, start, end=None, obj="person", caption="", conf=None, gid=None, tag=None):
    track[cam] += 1
    c = conf if conf is not None else r.uniform(0.75, 0.98)
    if args.noisy: c = max(0.5, c - r.uniform(0, 0.2))
    ev = {"event_id": None, "start_time": start, "end_time": end, "camera_id": cam,
          "zone": CAMERAS[cam], "event_type": etype, "object_type": obj,
          "track_id": track[cam], "global_id": gid, "confidence": round(c, 2),
          "caption": cap(caption), "media_path": None, "source": "mock"}
    if args.noisy and tag is None and etype in VAGUE and r.random() < 0.15:
        ev["caption"] = VAGUE[etype]
    events.append(ev)
    if tag: tags.setdefault(tag, []).append(ev)
    return ev

# ---------------- normal traffic ----------------
pid = [0]
def new_pid():
    pid[0] += 1
    return f"p_{pid[0]:04d}"

ENTER = {7: 8, 8: 35, 9: 20, 10: 8, 11: 6, 12: 10, 13: 10, 14: 6, 15: 5, 16: 6}
EXIT = {12: 6, 13: 8, 14: 4, 15: 4, 16: 20, 17: 35, 18: 12, 19: 6, 20: 4}
VEH = {7: 6, 8: 8, 9: 3, 10: 2, 11: 2, 12: 3, 13: 2, 14: 1, 15: 1, 16: 2, 17: 1}

entered = []
for h, n in ENTER.items():
    for _ in range(round(n * args.scale)):
        t, g = rand_in_hour(h), new_pid()
        add("person_enter", "cam1", t, caption=f"{person()} enters the building through the main entrance", gid=g)
        entered.append((t, g))
entered.sort()

exit_times = sorted(rand_in_hour(h) for h, n in EXIT.items() for _ in range(round(n * args.scale)))
used = set()
for t in exit_times:
    pool = [g for (te, g) in entered if te < t and g not in used]
    g = r.choice(pool) if pool else new_pid()
    used.add(g)
    add("person_exit", "cam1", t, caption=f"{person()} leaves the building through the main entrance", gid=g)

for h, n in VEH.items():
    for _ in range(n):
        t = rand_in_hour(h)
        end = min(t + timedelta(hours=r.randint(1, 8)), T(23, 59))
        add("vehicle_parked", "cam2", t, end, "vehicle",
            f"a {r.choice(COLORS)} {r.choice(CARS)} parks in the parking area", gid=None)

# ---------------- scripted incidents (also the ground truth) ----------------
INC = []  # incident descriptions
def incident(key, desc, suspicious, note=""):
    INC.append({"key": key, "description": desc, "suspicious": suspicious, "note": note})

add("crowd", "cam1", T(8, 30), T(8, 40), caption="a group of about 15 people gathers at the entrance and blocks the doorway", tag="crowd")
incident("crowd", "Crowd at the entrance 08:30-08:40", False, "normal morning rush, congestion")

add("fall", "cam3", T(9, 42, 10), T(9, 42, 40), caption="a person slips and falls near the reception desk and another person helps them stand up", tag="fall", gid="p_9001")
incident("fall", "Person falls in the lobby at 09:42", False, "needs assistance, not a threat")

add("loitering", "cam2", T(10, 40), T(10, 43), caption="a man in a grey hoodie walks slowly between parked cars and looks into car windows for 3 minutes", tag="loiter_parking", gid="p_9002")
incident("loiter_parking", "Suspicious loitering in the parking lot at 10:40", True)

add("abandoned_object", "cam3", T(11, 5), T(11, 17), obj="object", caption="a black backpack is left unattended on a bench in the lobby for 12 minutes", tag="abandoned", gid=None)
incident("abandoned", "Abandoned backpack in the lobby 11:05-11:17", True)

add("illegal_parking", "cam2", T(13, 20), T(13, 55), obj="vehicle", caption="a white van is parked in the no-parking zone next to the gate for 35 minutes", tag="illegal_parking")
incident("illegal_parking", "Illegal parking at the gate 13:20-13:55", True)

add("loitering", "cam1", T(14, 12, 5), T(14, 17, 10), caption="a man in a dark jacket stands near the entrance for 5 minutes, looking at his phone and glancing inside repeatedly", tag="loiter_entrance", gid="p_9003")
incident("loiter_entrance", "Loitering near the entrance 14:12-14:17", True)

add("zone_intrusion", "cam4", T(14, 55, 30), T(14, 56, 10), caption="a person without a visible badge opens the door of the restricted area and goes inside", tag="intrusion_day", gid="p_9004")
incident("intrusion_day", "Unauthorised entry to the restricted area at 14:55 (office hours)", True)

add("fight", "cam2", T(16, 48, 20), T(16, 49, 5), caption="two men push and shove each other between parked cars", tag="fight", gid=None)
incident("fight", "Fight in the parking lot at 16:48", True)

add("person_enter", "cam1", T(17, 25), caption="a woman in a beige coat carrying a laptop bag enters the building late in the day", tag="late_employee", gid="p_9101")
incident("late_employee", "Late employee enters at 17:25", False, "normal, known employee")

add("person_enter", "cam1", T(18, 2), caption="a cleaner in a blue uniform pushing a cleaning cart enters the building", tag="cleaner", gid="p_9201")
add("zone_intrusion", "cam4", T(18, 20), T(18, 35), caption="a cleaner in a blue uniform with a cleaning cart enters the restricted area", tag="cleaner", gid="p_9201")
add("person_exit", "cam1", T(19, 40), caption="a cleaner in a blue uniform pushing a cleaning cart leaves the building", tag="cleaner", gid="p_9201")
incident("cleaner", "Cleaner works after hours 18:02-19:40 incl. restricted area 18:20", False, "benign after-hours case: looks suspicious but is normal")

add("person_enter", "cam1", T(19, 35), caption="a security guard in a dark uniform enters the building for a night round", tag="guard", gid="p_9301")
add("person_exit", "cam1", T(20, 10), caption="a security guard in a dark uniform leaves the building", tag="guard", gid="p_9301")
incident("guard", "Security guard round 19:35-20:10", False, "normal, staff")

add("zone_intrusion", "cam4", T(23, 40, 15), T(23, 41, 20), caption="a person in a dark hoodie opens the restricted area door and enters while the area is dark", tag="intrusion_night", gid="p_9005")
incident("intrusion_night", "Night intrusion into the restricted area at 23:40", True)

# ---------------- finalise ----------------
events.sort(key=lambda e: e["start_time"])
for i, e in enumerate(events, 1):
    e["event_id"] = f"evt_{i:06d}"
    e["media_path"] = f"clips/{e['camera_id']}/{e['event_id']}.mp4"
    h = e["start_time"].hour
    e["is_after_hours"] = not (OFFICE[0] <= h < OFFICE[1])
    e["zone_type"] = ZONE_TYPE[e["zone"]]
    e["day_of_week"] = e["start_time"].strftime("%A")

def iso(x): return x.isoformat() if x else None
out = []
for e in events:
    assert e["event_type"] in EVENT_TYPES and all(e.get(k) is not None for k in REQUIRED), e
    d = dict(e); d["start_time"] = iso(e["start_time"]); d["end_time"] = iso(e["end_time"])
    out.append(d)

# ---------------- ground truth (computed from the final data) ----------------
def hm(e): return e["start_time"].strftime("%H:%M")
def sel(**kw): return [e for e in events if all(e[k] == v for k, v in kw.items())]
def between(evs, a, b): return [e for e in evs if a <= e["start_time"].hour * 60 + e["start_time"].minute < b]
def ids(evs): return [e["event_id"] for e in evs]

enters = sel(event_type="person_enter")
after17 = [e for e in enters if e["start_time"] >= T(17)]
outside = [e for e in enters if e["is_after_hours"]]
intr = sel(event_type="zone_intrusion")
loit_ent = [e for e in sel(event_type="loitering") if e["zone"] == "entrance"]

def count(by):
    d = {}
    for e in events: d[e[by]] = d.get(e[by], 0) + 1
    return dict(sorted(d.items()))

qa = [
 {"q": "How many people entered the building after 17:00?", "type": "count", "answer": len(after17), "event_ids": ids(after17)},
 {"q": "How many people entered the building outside office hours (before 08:00 or after 17:00)?", "type": "count", "answer": len(outside), "event_ids": ids(outside)},
 {"q": "How many people entered between 08:00 and 09:00?", "type": "count", "answer": len(between(enters, 480, 540)), "event_ids": ids(between(enters, 480, 540))},
 {"q": "Did anyone enter the restricted area today?", "type": "lookup", "answer": f"Yes, {len(intr)} entries at " + ", ".join(hm(e) for e in intr), "event_ids": ids(intr)},
 {"q": "Show all incidents involving abandoned objects.", "type": "lookup", "answer": f"1 incident at {hm(sel(event_type='abandoned_object')[0])} in the lobby", "event_ids": ids(sel(event_type="abandoned_object"))},
 {"q": "Was anyone loitering near the entrance?", "type": "search", "answer": f"Yes, one person at {hm(loit_ent[0])} for about 5 minutes", "event_ids": ids(loit_ent)},
 {"q": "How many vehicles parked illegally?", "type": "count", "answer": len(sel(event_type="illegal_parking")), "event_ids": ids(sel(event_type="illegal_parking"))},
 {"q": "Did anyone fall today?", "type": "lookup", "answer": f"Yes, one fall at {hm(sel(event_type='fall')[0])} in the lobby", "event_ids": ids(sel(event_type="fall"))},
 {"q": "How many events did cam2 record?", "type": "count", "answer": len(sel(camera_id="cam2")), "event_ids": []},
 {"q": "What happened between 14:00 and 14:30?", "type": "summary", "key_facts": ["loitering near the entrance 14:12-14:17"], "event_ids": ids([e for e in between(events, 840, 870) if e["event_type"] not in ("person_enter", "person_exit", "vehicle_parked")])},
 {"q": "Describe the activities around the parking lot.", "type": "summary", "key_facts": ["suspicious loitering 10:40", "illegal parking 13:20-13:55", "fight 16:48", f"{len(sel(event_type='vehicle_parked'))} vehicles parked during the day"], "event_ids": ids([e for e in events if e["zone"] == "parking" and e["event_type"] != "vehicle_parked"])},
 {"q": "Summarize today's security events.", "type": "summary", "key_facts": [i["description"] for i in INC], "event_ids": []},
 {"q": "Was there a fire in the lobby?", "type": "trap", "answer": "No matching events", "event_ids": []},
 {"q": "Was there a fight at the entrance?", "type": "trap", "answer": "No matching events (the only fight was in the parking lot)", "event_ids": []},
 {"q": "Did anyone enter the restricted area between 09:00 and 12:00?", "type": "trap", "answer": "No matching events", "event_ids": []},
 {"q": "Was there any intrusion between 00:00 and 06:00?", "type": "trap", "answer": "No matching events", "event_ids": []},
]
for q in qa:   # sanity check on traps
    if q["type"] == "trap": assert "No matching" in q["answer"]
assert not between(intr, 540, 720) and not between(intr, 0, 360)
assert not [e for e in sel(event_type="fight") if e["zone"] == "entrance"]

incidents = []
for i in INC:
    evs = tags[i["key"]]
    incidents.append({**i, "type": evs[0]["event_type"] if len(evs) == 1 else "multiple",
                      "zone": evs[0]["zone"], "start": hm(evs[0]), "event_ids": ids(evs)})

truth = {
  "date": DAY.date().isoformat(), "seed": args.seed, "noisy": args.noisy,
  "site": {"cameras": CAMERAS, "office_hours": "08:00-17:00", "restricted_zones": ["restricted"]},
  "stats": {"events_total": len(events), "by_type": count("event_type"), "by_zone": count("zone"),
            "by_camera": count("camera_id"), "people_entered_total": len(enters),
            "people_entered_after_17": len(after17), "people_entered_outside_office_hours": len(outside),
            "zone_intrusions": len(intr)},
  "incidents": incidents, "qa": qa}

json.dump(out, open("events.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump(truth, open("ground_truth.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"events.json: {len(events)} events | ground_truth.json: {len(incidents)} incidents, {len(qa)} QA pairs")
print(json.dumps(truth["stats"], indent=1))