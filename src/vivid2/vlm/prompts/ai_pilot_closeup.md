- decision: "report" (a person matching the brief: report them at point to the rescue team), "dismiss" (not a missing person: leave it) or "look_again" (take another close-up).
- after: what the drone does once this closer look is over (with "report" or "dismiss"): "return" (fly back to where it left the route and go on from there; the usual choice), "skip" (go on along the route from the nearest point ahead of the drone, leaving out the part in between), "replan" (plan a new route on the map of what the drone has seen) or "end_mission" (stop searching{home}).
- reason: one short sentence on why you chose this decision and what comes after.

The drone came down for a closer look at a possible person you saw from {seen_from:.0f} m above the ground. This is close-up {k} of at most {max_k}.
Status: {status}{known}
