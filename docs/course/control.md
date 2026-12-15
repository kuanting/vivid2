# Tutorial: the flight controller

A Competition A plan can set the gains of Lite's flight controller: `gains KP_POS KP_VEL KI_VEL KD_VEL`.
This tutorial explains Lite's quadrotor model and its controller, how to tune the gains, how fast a
drone can take a corner, and how to plan smooth trajectories with time-stamped setpoints. Notebook
[04 Control](notebooks/04_control_and_trajectories.ipynb) has every experiment on this page, and more.

## The model

Lite models the drone as a point mass at 50 Hz (a time step of 0.02 s). Its rotors make a thrust
vector; the controller chooses that vector, within limits, and the drone reaches it with a lag.

```
specific thrust f  (thrust / mass, m/s², NED)
  f_wanted = a_cmd − g                         g = (0, 0, 9.81) in NED: gravity points down
  limits:  upward thrust between 0.1 g and 2 g (thrust-to-weight 2)
           tilt at most 35°: |horizontal part| ≤ |vertical part| · tan 35°
  lag:     f follows f_wanted with a time constant of 0.15 s (the time the drone takes to tilt)
motion
  dv/dt = f + g − 0.3 · (v − wind)             linear drag against the air
  dp/dt = v
```

Two consequences matter for planning:

- **The acceleration limit.** Hovering, the drone can push sideways with at most g · tan 35° ≈ 6.9 m/s².
  It cannot stop or turn faster than that.
- **The lag.** A change of tilt takes about 0.15 s. A controller that asks for changes faster than that
  gets them late.

## The controller

The controller is *cascaded*: an outer position loop gives a velocity command, an inner velocity loop
gives the acceleration.

```
position loop (P):   v_cmd = v_ff + kp_pos · (p_ref − p)
                     limited to 15 m/s horizontally, 5 m/s up, 3 m/s down
velocity loop (PID): e = v_cmd − v
                     a_cmd = a_ff + kp_vel · e + ki_vel · ∫e dt + kd_vel · de/dt
                     the integral is clamped to ±3 m/s (anti-windup); de/dt is low-pass filtered (0.05 s)
```

`p_ref`, `v_ff` (velocity feed-forward) and `a_ff` (acceleration feed-forward) come from the plan: from
the waypoint follower's moving reference point, or from your setpoints.

| Gain | Default | Bounds | What it does |
|---|---|---|---|
| `kp_pos` | 1.0 | 0.2 to 4 | Position error → velocity command (1/s). Higher: tighter tracking, more overshoot |
| `kp_vel` | 2.0 | 0.5 to 8 | Velocity error → acceleration (1/s). The inner loop's speed |
| `ki_vel` | 0.2 | 0 to 4 | Removes steady errors: wind, drag |
| `kd_vel` | 0.0 | 0 to 0.5 | Damps the velocity loop; too much amplifies quick changes |

## A linear picture

Ignore the limits, the lag, `ki_vel` and `kd_vel`. The inner loop then gives dv/dt = kp_vel · e − 0.3 · v,
and the whole loop is a second-order system:

```
p'' + (kp_vel + 0.3) · p' + kp_vel · kp_pos · p = kp_vel · kp_pos · p_ref

natural frequency  ω_n = √(kp_vel · kp_pos)
damping ratio      ζ   = (kp_vel + 0.3) / (2 √(kp_vel · kp_pos))
```

With the defaults, ω_n = 1.41 rad/s and ζ = 0.81: a little under critical damping, a small overshoot. A
classic rule for cascades: keep the inner loop several times faster than the outer one, here
`kp_vel` ≳ 3 × `kp_pos`.

## What the linear picture misses

![Step responses and a corner](../assets/course/control.png)

The left figure shows a 20 m step, no gusts, for three sets of gains:

| Gains (kp_pos kp_vel ki_vel kd_vel) | ζ (linear) | Overshoot | Rise to 90 % | Settled within 2 % |
|---|---|---|---|---|
| soft: 0.5 1.0 0.1 0 | 0.92 | 0.2 % | 4.7 s | 6.3 s |
| default: 1 2 0.2 0 | 0.81 | 0.5 % | 3.0 s | 3.6 s |
| stiff: 2.5 6 1 0.1 | 0.81 | 25 % | 2.7 s | 6.5 s |

The stiff gains have the same linear damping as the defaults, rise only 0.3 s sooner, overshoot by 5 m
and take longer to settle. Two things the linear model leaves out cause it:

- **Saturation.** For the first two seconds all three curves are the same: the drone accelerates as hard
  as its 35° tilt allows, whatever the gains. The position loop starts to brake when kp_pos × error
  falls below the speed, that is at an error of speed / kp_pos. Braking from a speed v takes
  v² / (2 × 6.9 m/s²) metres. A stiff position loop brakes too late. Rule of thumb:
  **kp_pos ≲ 2 × 6.9 / v** for the speeds you fly (about 1 at 15 m/s, 1.7 at 8 m/s).
- **The lag.** With kp_vel = 6 the velocity loop's time constant (1/6 s) is as short as the 0.15 s
  tilt lag, which eats its damping.

Take one of them away and the stiff set still overshoots: 14 % without the lag, 10 % without the
limits. Both together make 25 %. `kd_vel` helps in the linear range (a 2 m step with 2.5 6 0 0.3
overshoots 0.1 %, without `kd_vel` 10 %) but not against saturation.

## Tuning, step by step

1. **Start from the defaults** and fly the tests below on a flat, tree-free spot high up (or on
   synthetic flat rasters), with the gusts off.
2. **The velocity loop.** Raise `kp_vel` until a velocity step settles quickly without oscillating. Keep
   1/kp_vel well above the 0.15 s lag: `kp_vel` up to about 3 to 4.
3. **The position loop.** Choose `kp_pos` for little overshoot on a step as long as your longest leg, at
   your speeds. Keep `kp_vel` ≳ 3 × `kp_pos`, and mind the braking rule above.
4. **Gusts and wind.** Fly with the gusts on (`gust_mps` 1 to 2.5 in the missions) and a mean wind. With
   only P terms, a steady 3 m/s wind leaves the drone 0.45 m off its point; with `ki_vel` 0.2, 0.15 m
   after 90 s. More `ki_vel` removes it faster, but too much overshoots (the integral keeps pushing
   after the error has gone).
5. **Check on missions.** Gains are part of the plan. The best gains are the ones that give the best
   mission scores, not the prettiest step: fly your practice missions with each candidate.

Measure, for each set: overshoot, rise time and settling time for a horizontal and a vertical step;
corner overshoot at your speeds; the position error in gusts; the mission scores. A table of these,
with the reasons for your choice, is a controller study.

## Corners

At a corner the reference point turns instantly; the drone cannot. In the right figure (gains 2 3 0.2 0)
it overshoots a 90° corner by 1.9 m at 4 m/s, 5.9 m at 8 m/s and 10.7 m at 12 m/s, and the gains hardly
change it (with the defaults: 1.7, 5.6 and 10.4 m).

**The turning radius.** A drone at speed v turning on a circle of radius R needs a sideways acceleration
v² / R, at most about 6.9 m/s². So at 12 m/s the tightest turn has R ≈ 12² / 6.9 = 21 m; at 8 m/s,
9 m; at 4 m/s, 2.3 m.

**Smoothing a corner.** Replace the corner by an arc of waypoints of radius R. At 12 m/s, with 6
waypoints on the arc, the overshoot falls from 10.4 m to 7.1 m (R 10 m), 4.0 m (R 20 m) and 1.9 m
(R 30 m), and the corner is flown a little faster. Or slow down: a short leg at lower speed before the
corner.

Why it matters: a lane end is often next to the trees at the edge of the area, the geofence or a
helicopter's corridor. 10 m of overshoot into a corridor costs 2 points a second; into a tree, the
mission.

## Smooth trajectories with setpoints

Waypoints are easy but crude: the speed jumps at every waypoint and the path has corners. With
**setpoints** you say where the drone should be, and when:

```
sp T N E ALT                       position at time T (s); velocity from the differences
sp T N E ALT VN VE VUP             with velocity (m/s, up positive): Lite also feeds forward the acceleration
sp T N E ALT VN VE VUP TILT PAN    and camera angles
```

Lite interpolates the position linearly between setpoints. With velocities given, it interpolates them
too and feeds forward the acceleration (the change of velocity over the interval), so the controller only
corrects small errors. Before the first setpoint the drone flies straight to it, arriving on time;
after the last it holds it. Setpoints must be at least 0.2 s apart (5000 entries: 1000 s at that rate).

**Designing a trajectory.**

1. Choose the path: straight lanes, joined by arcs of radius R.
2. Choose the speed along it: a cruise speed on the lanes, and at most √(a_side × R) on an arc, with
   a_side well below 6.9 m/s² (4 to 5 m/s² leaves room for gusts).
3. Change speed smoothly: a trapezoid profile (constant acceleration, cruise, constant deceleration)
   with |a| ≤ 4 to 5 m/s².
4. Sample position and velocity every 0.2 to 0.5 s and write `sp` entries.

Notebook 04 builds one and compares it with waypoints on the same path: tracking error and time.
Feasible setpoints are tracked to within a few tens of centimetres; infeasible ones (faster than the
drone can accelerate) are no better than waypoints.

## In VIVID 2

In the fly-off your plan is flown by Project AirSim's own controller: **your gains do not apply
there**, only your path, speeds and camera angles. VIVID 2's drone takes off about 10 s later and slows
at every waypoint, so a plan takes 1.1 to 1.25 times its Lite time there. Smooth, feasible plans carry
over best.
