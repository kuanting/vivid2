- action: what the drone does next. You are its pilot.
  "continue": fly on along the route.
  "inspect": fly down for a closer look at the possible person at point, then decide whether to report them{look_time}.
  "report": report the person at point to the rescue team now, without a closer look.
  "replan": plan a new route on the map of what the drone has seen.
  "end_mission": stop searching{home}.
- reason: one short sentence on why you chose this action. Leave it empty when you continue and saw no possible person.

Status: {status}{known}
