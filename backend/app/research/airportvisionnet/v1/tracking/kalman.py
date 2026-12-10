"""Constant-velocity Kalman filter on the image plane.

The state is ``(cx, cy, vx, vy)``. Velocity is pixels per second when ``dt``
is in seconds. This is not a ground speed. A world velocity exists only when
the caller supplies a homography or another ground-plane map.
"""

from __future__ import annotations

import torch


class KalmanCV:
    def __init__(self, cx: float, cy: float, process_position: float = 0.1, process_velocity: float = 1.0, measurement: float = 1.0) -> None:
        self.x = torch.tensor([cx, cy, 0.0, 0.0], dtype=torch.float64)
        self.P = torch.eye(4, dtype=torch.float64)
        self.P[2, 2] = 100.0
        self.P[3, 3] = 100.0
        self.process_position = process_position
        self.process_velocity = process_velocity
        self.measurement = measurement

    def predict(self, dt: float) -> torch.Tensor:
        if dt <= 0:
            raise ValueError("Kalman prediction needs a positive time step.")
        transition = torch.tensor(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        process = torch.diag(torch.tensor([self.process_position, self.process_position, self.process_velocity, self.process_velocity], dtype=torch.float64))
        self.x = transition @ self.x
        self.P = transition @ self.P @ transition.transpose(0, 1) + process
        return self.x.clone()

    def update(self, cx: float, cy: float) -> torch.Tensor:
        observation = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
        noise = torch.eye(2, dtype=torch.float64) * self.measurement
        measurement = torch.tensor([cx, cy], dtype=torch.float64)
        innovation = measurement - observation @ self.x
        covariance = observation @ self.P @ observation.transpose(0, 1) + noise
        gain = self.P @ observation.transpose(0, 1) @ torch.linalg.inv(covariance)
        self.x = self.x + gain @ innovation
        self.P = (torch.eye(4, dtype=torch.float64) - gain @ observation) @ self.P
        return self.x.clone()

    @property
    def position(self) -> torch.Tensor:
        return self.x[:2].clone()

    @property
    def image_velocity(self) -> torch.Tensor:
        return self.x[2:].clone()
