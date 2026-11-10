import time


class ObstacleAvoidance:
    """
    Obstacle avoidance using the Thymio's
    7 horizontal proximity sensors (5 front, 2 back).

    Same two-state structure as before, with three changes borrowed
    from the firmware Explorer behavior (mode.c, tick_explorer):

      1. Normal driving uses the Explorer's weighted sums instead of
         "straight / turn left / turn right" branches, so speed and
         steering change continuously with distance (no jumps at min_prox).
      2. A remembered turn side (turn_sign) breaks head-on ties and is
         kept through the backward escape, so the pivot turns away from
         the obstacle instead of always going left.
      3. A first-order low-pass on the wheel commands smooths the
         remaining switches between states.

    Parameters:
      wheel_velocity (300): base wheel speed
      delta (800): "near obstacle" threshold, counts towards max_turn
        (stored as min_prox)
      max_prox (2500): threshold to trigger an immediate backward move
      max_side (3500): threshold on left and right together that also
        triggers backward
      max_turn (15): max steps near an obstacle before forcing backward
      max_backward (10): steps spent reversing
      gain (6000): Explorer gain; larger = gentler reaction. The firmware
        uses 2000 at speed 150, which saturates almost immediately at 300
      smoothing (0.5): weight of the new command in the low-pass
        (1.0 = no smoothing)
    """

    def __init__(
        self,
        wheel_velocity=300,
        delta=800,
        gain=6000,
        smoothing=0.5,
        reset_after=1.0,
    ):
        self.wheel_velocity = wheel_velocity
        self.delta = delta
        self.min_prox = delta
        self.gain = gain
        self.smoothing = smoothing

        self.count_backward = 0
        self.count_turn = 0
        self.max_backward = 10
        self.max_turn = 15
        self.backward = False
        self.max_prox = 2500
        self.max_side = 3500

        # +1: obstacle treated as on the right -> turn left
        # -1: obstacle treated as on the left  -> turn right
        self.turn_sign = 1
        self.last = (0.0, 0.0)

        # If step_motion is not called for this many seconds, the next
        # call starts fresh automatically (no need to call reset()).
        self.reset_after = reset_after
        self._last_call = None

    @property
    def turn_direction(self):
        """Same meaning as the original attribute (read-only)."""
        return "left" if self.turn_sign > 0 else "right"

    def reset(self):
        """Clear all state, e.g. between runs that reuse one instance."""
        self.count_backward = 0
        self.count_turn = 0
        self.backward = False
        self.turn_sign = 1
        self.last = (0.0, 0.0)

    def step_motion(self, prox):
        """
        Compute the next (left, right) wheel velocities from a proximity
        reading.

        prox: list of 7 horizontal proximity sensor values (indices 0-4
        front, 5-6 back). Higher values mean closer obstacle.
        Returns: (left_velocity, right_velocity).
        """
        now = time.monotonic()
        if (self._last_call is not None and self.reset_after is not None
                and now - self._last_call > self.reset_after):
            self.reset()
        self._last_call = now
        return self._smooth(*self._raw_step(prox))

    def _raw_step(self, prox):
        prox = [int(x) for x in prox]  # avoids overflow with int16 arrays
        v = self.wheel_velocity
        left = prox[0] + prox[1]
        right = prox[3] + prox[4]
        closer = max(prox[:5])

        # Explorer signals
        ahead = prox[0] + 2 * prox[1] + 3 * prox[2] + 2 * prox[3] + prox[4]
        side = -4 * prox[0] - 3 * prox[1] + 3 * prox[3] + 4 * prox[4]

        # remember which side the obstacle is on (with hysteresis)
        if side > 400:
            self.turn_sign = 1
        elif side < -400:
            self.turn_sign = -1

        if not self.backward:
            if closer >= self.max_prox or (left >= self.max_side and right >= self.max_side):
                return self._start_backward()

            if closer >= self.min_prox:
                self.count_turn += 1
                if self.count_turn >= self.max_turn:
                    return self._start_backward()
            else:
                self.count_turn = 0

            # centre sensor pushes towards the remembered side: breaks ties
            side_eff = side + self.turn_sign * 2 * prox[2]
            l = v - (ahead + side_eff) * v / self.gain
            r = v - (ahead - side_eff) * v / self.gain
            return self._clip(l), self._clip(r)

        else:
            self.count_backward += 1
            pivot = (-v, v) if self.turn_sign > 0 else (v, -v)
            if self.count_backward < self.max_backward and prox[5] < self.min_prox and prox[6] < self.min_prox:
                return -v, -v
            elif self.count_backward < self.max_backward:
                # rear blocked: stop reversing, go straight to the pivot
                self.count_backward = self.max_backward
                return pivot
            elif self.count_backward < self.max_backward + 5:
                return pivot
            else:
                self.count_backward = 0
                self.backward = False
                return v, v

    def _start_backward(self):
        # turn_sign is kept, so the pivot after reversing
        # turns away from the obstacle that triggered it
        self.backward = True
        self.count_turn = 0
        return -self.wheel_velocity, -self.wheel_velocity

    def _clip(self, x):
        v = self.wheel_velocity
        return max(-v, min(v, x))

    def _smooth(self, l, r):
        a = self.smoothing
        l = a * l + (1 - a) * self.last[0]
        r = a * r + (1 - a) * self.last[1]
        self.last = (l, r)
        # integers, as Thymio motor targets require
        return int(round(l)), int(round(r))
