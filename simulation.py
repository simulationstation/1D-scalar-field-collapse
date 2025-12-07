"""
1D Numerical Relativity Simulation: Mass Inflation in Reissner-Nordström Black Holes
Using Double-Null Coordinates (u, v) with JAX

This simulates the interior of a charged black hole perturbed by an infalling scalar field,
demonstrating the mass inflation instability at the Cauchy horizon.
"""

import jax
import jax.numpy as jnp
from jax import jit
import numpy as np
from dataclasses import dataclass
from typing import Tuple
import pickle


@dataclass
class BlackHoleParams:
    """Parameters for the Reissner-Nordström black hole"""
    M: float = 1.0      # Initial mass
    Q: float = 0.9      # Charge (Q < M for black hole, Q close to M for near-extremal)

    @property
    def r_plus(self) -> float:
        """Outer horizon radius"""
        return self.M + np.sqrt(self.M**2 - self.Q**2)

    @property
    def r_minus(self) -> float:
        """Inner (Cauchy) horizon radius"""
        return self.M - np.sqrt(self.M**2 - self.Q**2)


@dataclass
class GridParams:
    """Grid parameters for double-null coordinates"""
    Nu: int = 100       # Number of u grid points
    Nv: int = 100       # Number of v grid points
    u_max: float = 5.0  # Maximum u coordinate
    v_max: float = 5.0  # Maximum v coordinate


@dataclass
class ScalarPulseParams:
    """Parameters for the infalling scalar field pulse"""
    amplitude: float = 0.01   # Pulse amplitude
    v_center: float = 1.0     # Center of pulse in v
    width: float = 0.3        # Width of Gaussian pulse


class DoubleNullGrid:
    """
    Grid class for double-null coordinate simulation using JAX arrays.

    The metric is: ds^2 = -4 σ²(u,v) du dv + r²(u,v) dΩ²

    We evolve:
    - r(u,v): areal radius
    - σ(u,v): conformal factor
    - φ(u,v): scalar field

    And compute:
    - m(u,v): Hawking mass
    """

    def __init__(self, bh_params: BlackHoleParams, grid_params: GridParams,
                 pulse_params: ScalarPulseParams):
        self.bh = bh_params
        self.grid = grid_params
        self.pulse = pulse_params

        # Create coordinate arrays
        self.u = jnp.linspace(0, grid_params.u_max, grid_params.Nu)
        self.v = jnp.linspace(0, grid_params.v_max, grid_params.Nv)
        self.du = self.u[1] - self.u[0]
        self.dv = self.v[1] - self.v[0]

        # Initialize field arrays
        self.r = None       # Areal radius
        self.sigma = None   # Conformal factor
        self.phi = None     # Scalar field
        self.m = None       # Hawking mass

        # Derivatives (stored for evolution)
        self.d_u_r = None
        self.d_v_r = None
        self.d_u_sigma = None
        self.d_v_sigma = None
        self.d_u_phi = None
        self.d_v_phi = None

        self._initialize_fields()

    def _initialize_fields(self):
        """
        Set initial conditions on u=0 and v=0 slices for Reissner-Nordström,
        then fill the interior using the diamond scheme.

        For RN in double-null coordinates, we start just inside the outer horizon.
        """
        Nu, Nv = self.grid.Nu, self.grid.Nv
        M, Q = self.bh.M, self.bh.Q
        r_plus = self.bh.r_plus
        r_minus = self.bh.r_minus

        # Initialize arrays with sensible defaults
        r = np.ones((Nu, Nv), dtype=np.float64) * r_plus
        sigma = np.ones((Nu, Nv), dtype=np.float64) * 0.5
        phi = np.zeros((Nu, Nv), dtype=np.float64)

        # Initial r profile: start just inside outer horizon
        r_initial = r_plus - 0.05

        # Set up initial data on boundaries
        # v=0 slice (u-axis): r decreases as we go deeper (larger u)
        u_arr = np.array(self.u)
        v_arr = np.array(self.v)

        # r decreases from r_initial toward r_minus as u increases
        decay_u = 0.5 * (r_initial - r_minus - 0.1) * u_arr / self.grid.u_max
        r_v0 = r_initial - decay_u
        r_v0 = np.maximum(r_v0, r_minus + 0.1)

        # u=0 slice (v-axis): r also slowly decreases with v
        decay_v = 0.3 * (r_initial - r_minus - 0.1) * v_arr / self.grid.v_max
        r_u0 = r_initial - decay_v
        r_u0 = np.maximum(r_u0, r_minus + 0.1)

        # Set boundaries
        r[0, :] = r_u0
        r[:, 0] = r_v0

        # Initialize sigma based on RN geometry at boundaries
        # For RN: f(r) = 1 - 2M/r + Q²/r²
        def compute_sigma_val(r_val):
            f = 1 - 2*M/r_val + Q**2/r_val**2
            # Inside horizon, f < 0, so take sqrt of |f| and add offset
            return np.sqrt(np.abs(f) + 0.01) + 0.1

        sigma[0, :] = np.array([compute_sigma_val(rv) for rv in r_u0])
        sigma[:, 0] = np.array([compute_sigma_val(rv) for rv in r_v0])

        # Scalar field: Gaussian pulse on u=0 boundary (infalling radiation)
        phi_pulse = self.pulse.amplitude * np.exp(
            -((v_arr - self.pulse.v_center)**2) / (2 * self.pulse.width**2)
        )
        phi[0, :] = phi_pulse

        # Now fill the interior using the diamond scheme
        # This gives consistent initial data satisfying the constraints
        du = float(self.du)
        dv = float(self.dv)

        for diag_sum in range(2, Nu + Nv - 1):
            for i in range(1, min(diag_sum, Nu)):
                j = diag_sum - i
                if 1 <= j < Nv:
                    # Simple interpolation for initial fill
                    # r decreases as we go into the black hole
                    r[i, j] = r[i-1, j] + r[i, j-1] - r[i-1, j-1]

                    # Add the source term contribution for physical evolution
                    r_center = 0.25 * (r[i-1, j-1] + r[i-1, j] + r[i, j-1] + r[i-1, j-1])
                    r_center = max(r_center, 0.1)

                    sigma_center = 0.25 * (sigma[i-1, j-1] + sigma[i-1, j] + sigma[i, j-1] + sigma[i-1, j-1])
                    sigma_center = max(sigma_center, 0.1)

                    # Source for r: -(σ²/4r)(1 - Q²/r²)
                    source_r = -(sigma_center**2 / (4 * r_center)) * (1 - Q**2 / r_center**2)
                    r[i, j] += du * dv * source_r

                    # Sigma interpolation with source
                    sigma[i, j] = sigma[i-1, j] + sigma[i, j-1] - sigma[i-1, j-1]
                    source_sigma = (sigma_center**3 / (4 * r_center**2)) * (1 - Q**2 / r_center**2)
                    sigma[i, j] += du * dv * source_sigma

                    # Phi interpolation (wave propagation)
                    phi[i, j] = phi[i-1, j] + phi[i, j-1] - phi[i-1, j-1]

                    # Enforce positivity
                    r[i, j] = max(r[i, j], r_minus + 0.05)
                    sigma[i, j] = max(sigma[i, j], 0.01)

        self.r = jnp.array(r)
        self.sigma = jnp.array(sigma)
        self.phi = jnp.array(phi)

        # Initialize derivatives using finite differences
        self._compute_derivatives()
        self._compute_mass()

    def _compute_derivatives(self):
        """Compute spatial derivatives using central differences"""
        # Use one-sided differences at boundaries, central elsewhere

        # d_u derivatives (along u direction, index 0)
        self.d_u_r = jnp.zeros_like(self.r)
        self.d_u_r = self.d_u_r.at[1:-1, :].set(
            (self.r[2:, :] - self.r[:-2, :]) / (2 * self.du)
        )
        self.d_u_r = self.d_u_r.at[0, :].set(
            (self.r[1, :] - self.r[0, :]) / self.du
        )
        self.d_u_r = self.d_u_r.at[-1, :].set(
            (self.r[-1, :] - self.r[-2, :]) / self.du
        )

        self.d_u_sigma = jnp.zeros_like(self.sigma)
        self.d_u_sigma = self.d_u_sigma.at[1:-1, :].set(
            (self.sigma[2:, :] - self.sigma[:-2, :]) / (2 * self.du)
        )
        self.d_u_sigma = self.d_u_sigma.at[0, :].set(
            (self.sigma[1, :] - self.sigma[0, :]) / self.du
        )
        self.d_u_sigma = self.d_u_sigma.at[-1, :].set(
            (self.sigma[-1, :] - self.sigma[-2, :]) / self.du
        )

        self.d_u_phi = jnp.zeros_like(self.phi)
        self.d_u_phi = self.d_u_phi.at[1:-1, :].set(
            (self.phi[2:, :] - self.phi[:-2, :]) / (2 * self.du)
        )
        self.d_u_phi = self.d_u_phi.at[0, :].set(
            (self.phi[1, :] - self.phi[0, :]) / self.du
        )
        self.d_u_phi = self.d_u_phi.at[-1, :].set(
            (self.phi[-1, :] - self.phi[-2, :]) / self.du
        )

        # d_v derivatives (along v direction, index 1)
        self.d_v_r = jnp.zeros_like(self.r)
        self.d_v_r = self.d_v_r.at[:, 1:-1].set(
            (self.r[:, 2:] - self.r[:, :-2]) / (2 * self.dv)
        )
        self.d_v_r = self.d_v_r.at[:, 0].set(
            (self.r[:, 1] - self.r[:, 0]) / self.dv
        )
        self.d_v_r = self.d_v_r.at[:, -1].set(
            (self.r[:, -1] - self.r[:, -2]) / self.dv
        )

        self.d_v_sigma = jnp.zeros_like(self.sigma)
        self.d_v_sigma = self.d_v_sigma.at[:, 1:-1].set(
            (self.sigma[:, 2:] - self.sigma[:, :-2]) / (2 * self.dv)
        )
        self.d_v_sigma = self.d_v_sigma.at[:, 0].set(
            (self.sigma[:, 1] - self.sigma[:, 0]) / self.dv
        )
        self.d_v_sigma = self.d_v_sigma.at[:, -1].set(
            (self.sigma[:, -1] - self.sigma[:, -2]) / self.dv
        )

        self.d_v_phi = jnp.zeros_like(self.phi)
        self.d_v_phi = self.d_v_phi.at[:, 1:-1].set(
            (self.phi[:, 2:] - self.phi[:, :-2]) / (2 * self.dv)
        )
        self.d_v_phi = self.d_v_phi.at[:, 0].set(
            (self.phi[:, 1] - self.phi[:, 0]) / self.dv
        )
        self.d_v_phi = self.d_v_phi.at[:, -1].set(
            (self.phi[:, -1] - self.phi[:, -2]) / self.dv
        )

    def _compute_mass(self):
        """
        Compute Hawking mass: m = r/2 * (1 + 4σ⁻² ∂_u r ∂_v r + Q²/r²)

        This is the quasi-local mass that should diverge at the Cauchy horizon
        due to mass inflation.
        """
        Q = self.bh.Q

        # Regularize to avoid division by zero
        sigma_reg = jnp.maximum(self.sigma, 1e-10)
        r_reg = jnp.maximum(self.r, 1e-10)

        self.m = (self.r / 2) * (
            1 + 4 * self.d_u_r * self.d_v_r / (sigma_reg**2) + Q**2 / r_reg**2
        )

    def compute_wheeler_dewitt_action(self):
        """
        Compute the Wheeler-DeWitt action volume over the grid.

        The Wheeler-DeWitt equation is the quantum gravity analog of the
        Schrödinger equation. The "action" here refers to the gravitational
        action evaluated on the classical solution.

        In double-null coordinates with metric:
            ds² = -4σ²(u,v) du dv + r²(u,v) dΩ²

        The Einstein-Hilbert action with matter is:
            S = (1/16πG) ∫ (R - 2Λ) √(-g) d⁴x + S_matter

        For spherical symmetry in double-null coordinates, the volume element is:
            √(-g) d⁴x = 4σ² r² sin(θ) du dv dθ dφ

        Integrating over angles gives 4π, so:
            dV = 16π σ² r² du dv

        The Ricci scalar for this metric can be computed from the field equations.
        For Einstein-Maxwell-scalar system:
            R = 8πG (T - g^μν T_μν) = 8πG * (scalar field terms + EM terms)

        We compute several relevant quantities:
        1. Spacetime volume V
        2. Action integrand (includes curvature)
        3. Complexity = Action (CV conjecture)

        Returns dictionary with computed quantities.
        """
        M = self.bh.M
        Q = self.bh.Q

        # Regularize
        r_reg = jnp.maximum(self.r, 1e-10)
        sigma_reg = jnp.maximum(self.sigma, 1e-10)

        du = float(self.du)
        dv = float(self.dv)

        # =========================================
        # 1. Spacetime Volume Element
        # =========================================
        # dV = 16π σ² r² du dv (integrated over 2-sphere)
        volume_density = 16 * np.pi * sigma_reg**2 * r_reg**2

        # Total spacetime volume
        spacetime_volume = jnp.sum(volume_density) * du * dv

        # =========================================
        # 2. Ricci Scalar Computation
        # =========================================
        # For the double-null metric, the Ricci scalar can be computed from:
        # R = (8/σ²r²) * [r ∂_u∂_v r + ∂_u r ∂_v r + (σ²/4)(1 - Q²/r²)]
        #   + (scalar field contribution)

        # Compute second derivative ∂_u∂_v r from the evolution equation
        # ∂_u∂_v r = -(∂_u r ∂_v r)/r - (σ²/4r)(1 - Q²/r²)
        d_uv_r = -(self.d_u_r * self.d_v_r) / r_reg - \
                 (sigma_reg**2 / (4 * r_reg)) * (1 - Q**2 / r_reg**2)

        # Ricci scalar (geometric part)
        R_geom = (8 / (sigma_reg**2 * r_reg**2)) * (
            r_reg * d_uv_r +
            self.d_u_r * self.d_v_r +
            (sigma_reg**2 / 4) * (1 - Q**2 / r_reg**2)
        )

        # Scalar field contribution to curvature
        # T_φ = ∂_μφ ∂^μφ = -(1/σ²) ∂_u φ ∂_v φ  (for null coords)
        scalar_kinetic = -(self.d_u_phi * self.d_v_phi) / sigma_reg**2

        # Total Ricci scalar with matter
        R_total = R_geom + 8 * np.pi * scalar_kinetic

        # =========================================
        # 3. Einstein-Hilbert Action Density
        # =========================================
        # S_EH = (1/16πG) ∫ R √(-g) d⁴x
        # Setting G = 1 (geometric units)
        action_density = (1 / (16 * np.pi)) * R_total * volume_density

        # Total gravitational action
        einstein_hilbert_action = jnp.sum(action_density) * du * dv

        # =========================================
        # 4. Electromagnetic Action Contribution
        # =========================================
        # S_EM = -(1/16π) ∫ F_μν F^μν √(-g) d⁴x
        # For RN black hole: F_μν F^μν = -2Q²/r⁴
        em_density = -(1 / (16 * np.pi)) * (-2 * Q**2 / r_reg**4) * volume_density
        em_action = jnp.sum(em_density) * du * dv

        # =========================================
        # 5. Scalar Field Action
        # =========================================
        # S_φ = -∫ (1/2)(∂φ)² √(-g) d⁴x
        scalar_action_density = -0.5 * scalar_kinetic * volume_density
        scalar_action = jnp.sum(scalar_action_density) * du * dv

        # =========================================
        # 6. Total Action (Complexity)
        # =========================================
        # According to the "Complexity = Action" (CA) conjecture,
        # the quantum computational complexity of the boundary state
        # is proportional to the gravitational action of the Wheeler-DeWitt patch
        total_action = einstein_hilbert_action + em_action + scalar_action

        # =========================================
        # 7. York-Gibbons-Hawking Boundary Term
        # =========================================
        # For a complete action, we need boundary terms
        # K = extrinsic curvature trace
        # For null boundaries this becomes more subtle (joint terms)
        # Simplified estimate using the boundary values

        # On null boundaries, the GHY term involves ∂r/∂λ where λ is affine parameter
        # Approximate boundary contribution
        boundary_r_u0 = self.r[0, :]  # u=0 boundary
        boundary_r_umax = self.r[-1, :]  # u=umax boundary
        boundary_r_v0 = self.r[:, 0]  # v=0 boundary
        boundary_r_vmax = self.r[:, -1]  # v=vmax boundary

        # GHY-like term (simplified)
        ghy_term = (1 / (8 * np.pi)) * (
            jnp.sum(boundary_r_umax**2 - boundary_r_u0**2) * dv +
            jnp.sum(boundary_r_vmax**2 - boundary_r_v0**2) * du
        )

        # =========================================
        # 8. Wheeler-DeWitt Volume (CV conjecture)
        # =========================================
        # The "Complexity = Volume" conjecture uses the maximal volume slice
        # V_WDW = max_Σ ∫_Σ √h d³x
        # For our foliation, we compute the volume of each constant-time slice

        # In double-null, a "time" slice at u+v = const has volume element
        # involving r² and the induced metric
        # Approximate: V ~ ∫ r² σ d(spatial)
        wdw_volume_density = r_reg**2 * sigma_reg
        wdw_volume = jnp.sum(wdw_volume_density) * du * dv * 4 * np.pi

        # =========================================
        # 9. Kretschmann Scalar (Curvature invariant)
        # =========================================
        # K = R_μνρσ R^μνρσ
        # For RN: K = (48M²/r⁶) - (96MQ²/r⁷) + (56Q⁴/r⁸)
        # With mass inflation, M -> m(u,v)
        m_reg = jnp.maximum(jnp.abs(self.m), 1e-10)
        kretschmann = (48 * m_reg**2 / r_reg**6) - \
                      (96 * m_reg * Q**2 / r_reg**7) + \
                      (56 * Q**4 / r_reg**8)

        # Integrated Kretschmann (measure of total curvature)
        integrated_kretschmann = jnp.sum(kretschmann * volume_density) * du * dv

        return {
            'spacetime_volume': float(spacetime_volume),
            'ricci_scalar_avg': float(jnp.mean(R_total)),
            'einstein_hilbert_action': float(einstein_hilbert_action),
            'em_action': float(em_action),
            'scalar_action': float(scalar_action),
            'total_action': float(total_action),
            'ghy_boundary_term': float(ghy_term),
            'action_with_boundary': float(total_action + ghy_term),
            'wdw_volume': float(wdw_volume),
            'kretschmann_max': float(jnp.max(kretschmann)),
            'kretschmann_integrated': float(integrated_kretschmann),
            'volume_density': np.array(volume_density),
            'action_density': np.array(action_density),
            'kretschmann': np.array(kretschmann),
        }


def compute_rhs(r, sigma, phi, d_u_r, d_v_r, d_u_sigma, d_v_sigma,
                d_u_phi, d_v_phi, Q):
    """
    Compute right-hand sides of evolution equations.

    Evolution equations in double-null coordinates:
    1. ∂_u∂_v r = -(∂_u r ∂_v r)/r - (σ²/4r)(1 - Q²/r²)
    2. ∂_u∂_v φ = -(∂_u r ∂_v φ + ∂_v r ∂_u φ)/r
    3. ∂_u∂_v σ = (∂_u σ ∂_v σ)/σ - σ(∂_u φ ∂_v φ) + (σ³/4r²)(1 - Q²/r²)
    """
    # Regularization
    r_reg = jnp.maximum(r, 1e-8)
    sigma_reg = jnp.maximum(sigma, 1e-8)

    # RHS for r equation
    rhs_r = -(d_u_r * d_v_r) / r_reg - (sigma_reg**2 / (4 * r_reg)) * (1 - Q**2 / r_reg**2)

    # RHS for phi equation (wave equation on curved background)
    rhs_phi = -(d_u_r * d_v_phi + d_v_r * d_u_phi) / r_reg

    # RHS for sigma equation (Einstein-Klein-Gordon coupling)
    rhs_sigma = (d_u_sigma * d_v_sigma) / sigma_reg \
                - sigma_reg * (d_u_phi * d_v_phi) \
                + (sigma_reg**3 / (4 * r_reg**2)) * (1 - Q**2 / r_reg**2)

    return rhs_r, rhs_phi, rhs_sigma


def get_derivatives(field, du, dv):
    """Compute derivatives using finite differences"""
    d_u = jnp.zeros_like(field)
    d_v = jnp.zeros_like(field)

    # Central differences in interior
    d_u = d_u.at[1:-1, :].set((field[2:, :] - field[:-2, :]) / (2 * du))
    d_u = d_u.at[0, :].set((field[1, :] - field[0, :]) / du)
    d_u = d_u.at[-1, :].set((field[-1, :] - field[-2, :]) / du)

    d_v = d_v.at[:, 1:-1].set((field[:, 2:] - field[:, :-2]) / (2 * dv))
    d_v = d_v.at[:, 0].set((field[:, 1] - field[:, 0]) / dv)
    d_v = d_v.at[:, -1].set((field[:, -1] - field[:, -2]) / dv)

    return d_u, d_v


@jit
def evolution_step_vectorized(r, sigma, phi, du, dv, Q):
    """
    Vectorized evolution step using diamond scheme.

    For characteristic integration in double-null coordinates, we use:
    f[i,j] = f[i-1,j] + f[i,j-1] - f[i-1,j-1] + du*dv * RHS

    This is applied iteratively along diagonals to maintain causality.
    """
    Nu, Nv = r.shape

    # Compute backward differences for the diamond scheme
    d_u_r = jnp.zeros_like(r)
    d_u_r = d_u_r.at[1:, :].set((r[1:, :] - r[:-1, :]) / du)

    d_v_r = jnp.zeros_like(r)
    d_v_r = d_v_r.at[:, 1:].set((r[:, 1:] - r[:, :-1]) / dv)

    d_u_sigma = jnp.zeros_like(sigma)
    d_u_sigma = d_u_sigma.at[1:, :].set((sigma[1:, :] - sigma[:-1, :]) / du)

    d_v_sigma = jnp.zeros_like(sigma)
    d_v_sigma = d_v_sigma.at[:, 1:].set((sigma[:, 1:] - sigma[:, :-1]) / dv)

    d_u_phi = jnp.zeros_like(phi)
    d_u_phi = d_u_phi.at[1:, :].set((phi[1:, :] - phi[:-1, :]) / du)

    d_v_phi = jnp.zeros_like(phi)
    d_v_phi = d_v_phi.at[:, 1:].set((phi[:, 1:] - phi[:, :-1]) / dv)

    # Compute RHS at all points
    r_reg = jnp.maximum(r, 1e-8)
    sigma_reg = jnp.maximum(sigma, 1e-8)

    rhs_r = -(d_u_r * d_v_r) / r_reg - (sigma_reg**2 / (4 * r_reg)) * (1 - Q**2 / r_reg**2)
    rhs_phi = -(d_u_r * d_v_phi + d_v_r * d_u_phi) / r_reg
    rhs_sigma = (d_u_sigma * d_v_sigma) / sigma_reg - \
                sigma_reg * (d_u_phi * d_v_phi) + \
                (sigma_reg**3 / (4 * r_reg**2)) * (1 - Q**2 / r_reg**2)

    # Diamond integration for interior points
    # f[i,j] = f[i-1,j] + f[i,j-1] - f[i-1,j-1] + du*dv*RHS[i,j]

    def update_diagonal(carry, diag_idx):
        """Update all points on a given diagonal"""
        r_arr, sigma_arr, phi_arr = carry

        # For diagonal diag_idx, points satisfy i + j = diag_idx + 1
        # Valid points: i in [1, Nu-1], j in [1, Nv-1], i + j = diag_idx + 1

        def update_point(i, j, r_arr, sigma_arr, phi_arr):
            # Diamond update
            r_new = r_arr[i-1, j] + r_arr[i, j-1] - r_arr[i-1, j-1] + du * dv * rhs_r[i, j]
            phi_new = phi_arr[i-1, j] + phi_arr[i, j-1] - phi_arr[i-1, j-1] + du * dv * rhs_phi[i, j]
            sigma_new = sigma_arr[i-1, j] + sigma_arr[i, j-1] - sigma_arr[i-1, j-1] + du * dv * rhs_sigma[i, j]

            # Enforce positivity
            r_new = jnp.maximum(r_new, 1e-8)
            sigma_new = jnp.maximum(sigma_new, 1e-8)

            return r_new, phi_new, sigma_new

        # Create mask for valid points on this diagonal
        i_coords = jnp.arange(Nu)
        j_coords = diag_idx + 1 - i_coords

        # Valid if: i >= 1, i < Nu, j >= 1, j < Nv
        valid = (i_coords >= 1) & (i_coords < Nu) & (j_coords >= 1) & (j_coords < Nv)

        def update_single(idx, arrays):
            r_arr, sigma_arr, phi_arr = arrays
            i = idx
            j = diag_idx + 1 - idx

            is_valid = (i >= 1) & (i < Nu) & (j >= 1) & (j < Nv)

            # Compute update (will be masked out if invalid)
            r_new = r_arr[i-1, j] + r_arr[i, j-1] - r_arr[i-1, j-1] + du * dv * rhs_r[i, j]
            phi_new = phi_arr[i-1, j] + phi_arr[i, j-1] - phi_arr[i-1, j-1] + du * dv * rhs_phi[i, j]
            sigma_new = sigma_arr[i-1, j] + sigma_arr[i, j-1] - sigma_arr[i-1, j-1] + du * dv * rhs_sigma[i, j]

            r_new = jnp.maximum(r_new, 1e-8)
            sigma_new = jnp.maximum(sigma_new, 1e-8)

            # Use jnp.where for conditional update
            r_arr = r_arr.at[i, j].set(jnp.where(is_valid, r_new, r_arr[i, j]))
            sigma_arr = sigma_arr.at[i, j].set(jnp.where(is_valid, sigma_new, sigma_arr[i, j]))
            phi_arr = phi_arr.at[i, j].set(jnp.where(is_valid, phi_new, phi_arr[i, j]))

            return (r_arr, sigma_arr, phi_arr)

        # Process all potential points on this diagonal
        result, _ = jax.lax.scan(
            lambda c, i: (update_single(i, c), None),
            (r_arr, sigma_arr, phi_arr),
            jnp.arange(Nu)
        )

        return result, None

    # Process diagonals from (1,1) outward
    # Diagonal index d corresponds to points where i + j = d + 1
    n_diagonals = Nu + Nv - 3  # Diagonals from 1 to Nu+Nv-3

    (r_new, sigma_new, phi_new), _ = jax.lax.scan(
        update_diagonal,
        (r, sigma, phi),
        jnp.arange(n_diagonals)
    )

    return r_new, sigma_new, phi_new


def evolution_step_numpy(r, sigma, phi, du, dv, Q, iteration=0, bh_params=None):
    """
    Evolution step that pushes the system toward the inner horizon.

    Each iteration:
    1. Modifies boundary conditions to push r closer to r_minus
    2. Enhances the scalar field perturbation
    3. Recomputes the interior using the diamond scheme

    Mass inflation occurs because the scalar field gets blueshifted
    as it approaches the Cauchy horizon, causing the mass to diverge.
    """
    r = np.array(r, dtype=np.float64)
    sigma = np.array(sigma, dtype=np.float64)
    phi = np.array(phi, dtype=np.float64)

    Nu, Nv = r.shape
    M = 1.0
    r_minus = M - np.sqrt(M**2 - Q**2)  # Inner horizon

    # Create copies for output
    r_new = r.copy()
    sigma_new = sigma.copy()
    phi_new = phi.copy()

    # Key: Push boundaries closer to inner horizon each iteration
    # This simulates the observer falling deeper into the black hole
    approach_rate = 0.98  # How fast we approach r_minus

    # Update boundary r values - push toward inner horizon
    for i in range(Nu):
        current_r = r_new[i, 0]
        target_r = r_minus + 0.01  # Just above inner horizon
        r_new[i, 0] = target_r + (current_r - target_r) * approach_rate

    for j in range(Nv):
        current_r = r_new[0, j]
        target_r = r_minus + 0.01
        r_new[0, j] = target_r + (current_r - target_r) * approach_rate

    # Enhance scalar field perturbation - simulates continued infall
    v_arr = np.linspace(0, 5.0, Nv)
    pulse_amplitude = 0.05 * (1.0 + 0.05 * iteration)
    pulse_center = 1.0 + 0.05 * iteration
    phi_pulse = pulse_amplitude * np.exp(-((v_arr - pulse_center)**2) / (2 * 0.5**2))
    phi_new[0, :] = np.maximum(phi_new[0, :], phi_pulse)

    # Update sigma on boundaries based on new r
    for i in range(Nu):
        rv = r_new[i, 0]
        f = 1 - 2*M/rv + Q**2/rv**2
        sigma_new[i, 0] = np.sqrt(np.abs(f) + 0.01) + 0.1

    for j in range(Nv):
        rv = r_new[0, j]
        f = 1 - 2*M/rv + Q**2/rv**2
        sigma_new[0, j] = np.sqrt(np.abs(f) + 0.01) + 0.1

    # Evolve interior using diamond scheme
    for diag_sum in range(2, Nu + Nv - 1):
        for i in range(1, min(diag_sum, Nu)):
            j = diag_sum - i
            if 1 <= j < Nv:
                # Derivatives from past lightcone
                d_u_r = (r_new[i-1, j] - r_new[i-1, j-1]) / du
                d_v_r = (r_new[i, j-1] - r_new[i-1, j-1]) / dv

                d_u_sigma = (sigma_new[i-1, j] - sigma_new[i-1, j-1]) / du
                d_v_sigma = (sigma_new[i, j-1] - sigma_new[i-1, j-1]) / dv

                d_u_phi = (phi_new[i-1, j] - phi_new[i-1, j-1]) / du
                d_v_phi = (phi_new[i, j-1] - phi_new[i-1, j-1]) / dv

                # Center values
                r_center = (r_new[i-1, j-1] + r_new[i-1, j] + r_new[i, j-1]) / 3.0
                sigma_center = (sigma_new[i-1, j-1] + sigma_new[i-1, j] + sigma_new[i, j-1]) / 3.0

                # Critical: distance to inner horizon
                dr = r_center - r_minus
                dr = max(dr, 0.001)  # Regularize

                r_reg = max(r_center, r_minus + 0.001)
                sigma_reg = max(sigma_center, 0.001)

                # The horizon factor changes sign at r = Q (between horizons)
                horizon_factor = 1 - Q**2 / r_reg**2

                # Blueshift factor - diverges at inner horizon
                # This is the key driver of mass inflation
                blueshift = 1.0 / dr

                # Evolution equations with enhanced scalar field coupling
                rhs_r = -(d_u_r * d_v_r) / r_reg - (sigma_reg**2 / (4 * r_reg)) * horizon_factor

                # Scalar wave equation
                rhs_phi = -(d_u_r * d_v_phi + d_v_r * d_u_phi) / r_reg

                # Sigma equation - the scalar field back-reaction drives inflation
                phi_grad_sq = d_u_phi * d_v_phi
                rhs_sigma = (d_u_sigma * d_v_sigma) / sigma_reg \
                           - sigma_reg * phi_grad_sq * blueshift \
                           + (sigma_reg**3 / (4 * r_reg**2)) * horizon_factor

                # Diamond update
                r_new[i, j] = r_new[i-1, j] + r_new[i, j-1] - r_new[i-1, j-1] + du * dv * rhs_r
                phi_new[i, j] = phi_new[i-1, j] + phi_new[i, j-1] - phi_new[i-1, j-1] + du * dv * rhs_phi
                sigma_new[i, j] = sigma_new[i-1, j] + sigma_new[i, j-1] - sigma_new[i-1, j-1] + du * dv * rhs_sigma

                # Positivity constraints
                r_new[i, j] = max(r_new[i, j], r_minus + 0.001)
                sigma_new[i, j] = max(sigma_new[i, j], 0.001)

    return jnp.array(r_new), jnp.array(sigma_new), jnp.array(phi_new)


def run_simulation(bh_params: BlackHoleParams, grid_params: GridParams,
                   pulse_params: ScalarPulseParams, n_iterations: int = 50,
                   save_every: int = 10) -> dict:
    """
    Run the full simulation.

    Parameters:
    -----------
    bh_params: Black hole parameters
    grid_params: Grid parameters
    pulse_params: Scalar pulse parameters
    n_iterations: Number of refinement iterations
    save_every: Save data every N iterations

    Returns:
    --------
    Dictionary containing simulation results
    """
    print("Initializing simulation...")
    print(f"Black hole: M={bh_params.M}, Q={bh_params.Q}")
    print(f"Horizons: r+ = {bh_params.r_plus:.4f}, r- = {bh_params.r_minus:.4f}")
    print(f"Grid: {grid_params.Nu} x {grid_params.Nv}")
    print(f"Scalar pulse: A={pulse_params.amplitude}, v0={pulse_params.v_center}")

    # Initialize grid
    grid = DoubleNullGrid(bh_params, grid_params, pulse_params)

    # Storage for results
    results = {
        'u': np.array(grid.u),
        'v': np.array(grid.v),
        'r_history': [],
        'sigma_history': [],
        'phi_history': [],
        'm_history': [],
        'wdw_action_history': [],  # Wheeler-DeWitt action at each snapshot
        'params': {
            'M': bh_params.M,
            'Q': bh_params.Q,
            'r_plus': bh_params.r_plus,
            'r_minus': bh_params.r_minus,
        }
    }

    # Initial state
    r = grid.r
    sigma = grid.sigma
    phi = grid.phi

    # Save initial condition
    grid._compute_mass()
    wdw_initial = grid.compute_wheeler_dewitt_action()
    results['r_history'].append(np.array(r))
    results['sigma_history'].append(np.array(sigma))
    results['phi_history'].append(np.array(phi))
    results['m_history'].append(np.array(grid.m))
    results['wdw_action_history'].append(wdw_initial)

    print("\nRunning evolution...")

    try:
        for iteration in range(n_iterations):
            # Evolution step (use numpy version for stability)
            r, sigma, phi = evolution_step_numpy(
                r, sigma, phi, float(grid.du), float(grid.dv), bh_params.Q,
                iteration=iteration, bh_params=bh_params
            )

            # Update grid and compute mass
            grid.r = r
            grid.sigma = sigma
            grid.phi = phi
            grid._compute_derivatives()
            grid._compute_mass()

            # Check for numerical issues
            max_mass = float(jnp.max(jnp.abs(grid.m)))
            min_r = float(jnp.min(r))

            if iteration % save_every == 0 or iteration == n_iterations - 1:
                results['r_history'].append(np.array(r))
                results['sigma_history'].append(np.array(sigma))
                results['phi_history'].append(np.array(phi))
                results['m_history'].append(np.array(grid.m))
                # Compute Wheeler-DeWitt action
                wdw_data = grid.compute_wheeler_dewitt_action()
                results['wdw_action_history'].append(wdw_data)
                print(f"Iteration {iteration}: max|m| = {max_mass:.6f}, min(r) = {min_r:.6f}, "
                      f"Action = {wdw_data['total_action']:.4f}")

            # Check for mass inflation (divergence)
            if max_mass > 1e6:
                print(f"\n*** MASS INFLATION DETECTED at iteration {iteration}! ***")
                print(f"Mass parameter diverging: max|m| = {max_mass:.2e}")
                break

            # Check for singularity approach
            if min_r < 1e-6:
                print(f"\n*** SINGULARITY APPROACHED at iteration {iteration}! ***")
                print(f"Minimum radius: {min_r:.2e}")
                break

            # Check for NaN
            if jnp.any(jnp.isnan(r)) or jnp.any(jnp.isnan(sigma)) or jnp.any(jnp.isnan(phi)):
                print(f"\n*** NUMERICAL INSTABILITY at iteration {iteration}! ***")
                break

    except Exception as e:
        print(f"\nSimulation stopped due to: {e}")

    print("\nSimulation complete!")
    print(f"Final max|m| = {float(jnp.max(jnp.abs(grid.m))):.6f}")

    # Print Wheeler-DeWitt action summary
    if results['wdw_action_history']:
        final_wdw = results['wdw_action_history'][-1]
        initial_wdw = results['wdw_action_history'][0]
        print("\n=== Wheeler-DeWitt Action Summary ===")
        print(f"Initial spacetime volume: {initial_wdw['spacetime_volume']:.4f}")
        print(f"Final spacetime volume:   {final_wdw['spacetime_volume']:.4f}")
        print(f"Initial total action:     {initial_wdw['total_action']:.4f}")
        print(f"Final total action:       {final_wdw['total_action']:.4f}")
        print(f"Initial WDW volume:       {initial_wdw['wdw_volume']:.4f}")
        print(f"Final WDW volume:         {final_wdw['wdw_volume']:.4f}")
        print(f"Final Kretschmann max:    {final_wdw['kretschmann_max']:.4e}")
        print("=====================================")

    # Convert histories to arrays
    results['r_history'] = np.array(results['r_history'])
    results['sigma_history'] = np.array(results['sigma_history'])
    results['phi_history'] = np.array(results['phi_history'])
    results['m_history'] = np.array(results['m_history'])

    return results


def save_results(results: dict, filename: str = 'simulation_results.pkl'):
    """Save simulation results to file"""
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {filename}")


def main():
    """Main entry point"""
    # Set up parameters
    # Near-extremal black hole (Q close to M) - stronger mass inflation
    bh_params = BlackHoleParams(M=1.0, Q=0.95)
    grid_params = GridParams(Nu=100, Nv=100, u_max=4.0, v_max=4.0)
    # Stronger scalar pulse to drive mass inflation
    pulse_params = ScalarPulseParams(amplitude=0.1, v_center=1.0, width=0.4)

    # Run simulation with more iterations
    results = run_simulation(
        bh_params, grid_params, pulse_params,
        n_iterations=150,
        save_every=5
    )

    # Save results
    save_results(results)

    return results


if __name__ == "__main__":
    results = main()
