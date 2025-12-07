"""
Visualization for Mass Inflation Simulation Results

Generates heatmaps of the Hawking mass function m(u,v) to demonstrate
mass inflation at the Cauchy horizon of a Reissner-Nordström black hole.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import matplotlib.gridspec as gridspec


def load_results(filename: str = 'simulation_results.pkl') -> dict:
    """Load simulation results from file"""
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    return results


def plot_mass_heatmap(results: dict, save_path: str = 'mass_inflation.png'):
    """
    Create a heatmap of the Hawking mass function m(u,v).

    Mass inflation manifests as a sharp spike (divergence) of the mass
    parameter near the inner (Cauchy) horizon.
    """
    u = results['u']
    v = results['v']
    m_history = results['m_history']
    params = results['params']

    # Get final mass distribution
    m_final = m_history[-1]

    # Create figure
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1])

    # Plot 1: Mass heatmap (linear scale)
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.pcolormesh(v, u, m_final, shading='auto', cmap='RdBu_r')
    ax1.set_xlabel('v (outgoing null coordinate)')
    ax1.set_ylabel('u (ingoing null coordinate)')
    ax1.set_title('Hawking Mass m(u,v) - Linear Scale')
    plt.colorbar(im1, ax=ax1, label='m')

    # Mark the inner horizon location (approximately)
    r_minus = params['r_minus']
    ax1.axhline(y=u[len(u)//2], color='white', linestyle='--', alpha=0.5,
                label=f'r- = {r_minus:.3f}')

    # Plot 2: Mass heatmap (log scale for seeing divergence)
    ax2 = fig.add_subplot(gs[0, 1])
    m_abs = np.abs(m_final)
    m_abs[m_abs < 1e-10] = 1e-10  # Avoid log(0)

    # Use symmetric log scale to handle negative values
    max_abs = np.max(m_abs)
    im2 = ax2.pcolormesh(v, u, m_final, shading='auto', cmap='RdBu_r',
                         norm=SymLogNorm(linthresh=0.1, linscale=1,
                                        vmin=-max_abs, vmax=max_abs))
    ax2.set_xlabel('v (outgoing null coordinate)')
    ax2.set_ylabel('u (ingoing null coordinate)')
    ax2.set_title('Hawking Mass m(u,v) - Symmetric Log Scale')
    plt.colorbar(im2, ax=ax2, label='m')

    # Plot 3: Mass evolution along a slice
    ax3 = fig.add_subplot(gs[1, 0])
    mid_u = len(u) // 2
    for i, m_snap in enumerate(m_history[::max(1, len(m_history)//5)]):
        label = f'Step {i * max(1, len(m_history)//5) * 5}'
        ax3.plot(v, m_snap[mid_u, :], label=label, alpha=0.7)
    ax3.set_xlabel('v')
    ax3.set_ylabel('m(u_mid, v)')
    ax3.set_title(f'Mass along u = {u[mid_u]:.2f} slice')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Maximum mass evolution
    ax4 = fig.add_subplot(gs[1, 1])
    max_masses = [np.max(np.abs(m)) for m in m_history]
    steps = np.arange(len(max_masses)) * 5  # Assuming save_every=5
    ax4.semilogy(steps, max_masses, 'b-', linewidth=2)
    ax4.set_xlabel('Evolution Step')
    ax4.set_ylabel('max|m|')
    ax4.set_title('Mass Inflation: Maximum Mass vs Time')
    ax4.grid(True, alpha=0.3)

    # Add text with parameters
    param_text = (f"Black Hole Parameters:\n"
                  f"M = {params['M']}\n"
                  f"Q = {params['Q']}\n"
                  f"r+ = {params['r_plus']:.4f}\n"
                  f"r- = {params['r_minus']:.4f}")
    ax4.text(0.95, 0.95, param_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def plot_field_evolution(results: dict, save_path: str = 'field_evolution.png'):
    """Plot the evolution of r, sigma, and phi fields"""
    u = results['u']
    v = results['v']
    r_history = results['r_history']
    sigma_history = results['sigma_history']
    phi_history = results['phi_history']
    params = results['params']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Initial conditions (top row)
    im0 = axes[0, 0].pcolormesh(v, u, r_history[0], shading='auto', cmap='viridis')
    axes[0, 0].set_title('Initial r(u,v)')
    axes[0, 0].set_ylabel('u')
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].pcolormesh(v, u, sigma_history[0], shading='auto', cmap='plasma')
    axes[0, 1].set_title('Initial σ(u,v)')
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].pcolormesh(v, u, phi_history[0], shading='auto', cmap='coolwarm')
    axes[0, 2].set_title('Initial φ(u,v) - Scalar Field')
    plt.colorbar(im2, ax=axes[0, 2])

    # Final state (bottom row)
    im3 = axes[1, 0].pcolormesh(v, u, r_history[-1], shading='auto', cmap='viridis')
    axes[1, 0].set_title('Final r(u,v)')
    axes[1, 0].set_xlabel('v')
    axes[1, 0].set_ylabel('u')
    plt.colorbar(im3, ax=axes[1, 0])

    im4 = axes[1, 1].pcolormesh(v, u, sigma_history[-1], shading='auto', cmap='plasma')
    axes[1, 1].set_title('Final σ(u,v)')
    axes[1, 1].set_xlabel('v')
    plt.colorbar(im4, ax=axes[1, 1])

    im5 = axes[1, 2].pcolormesh(v, u, phi_history[-1], shading='auto', cmap='coolwarm')
    axes[1, 2].set_title('Final φ(u,v) - Scalar Field')
    axes[1, 2].set_xlabel('v')
    plt.colorbar(im5, ax=axes[1, 2])

    # Add horizon markers
    r_minus = params['r_minus']
    for ax in axes.flat:
        ax.set_aspect('equal')

    fig.suptitle(f'Field Evolution: Reissner-Nordström (M={params["M"]}, Q={params["Q"]})',
                 fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def plot_radius_contours(results: dict, save_path: str = 'radius_contours.png'):
    """Plot contours of constant areal radius to visualize the geometry"""
    u = results['u']
    v = results['v']
    r_final = results['r_history'][-1]
    m_final = results['m_history'][-1]
    params = results['params']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Radius contours
    V, U = np.meshgrid(v, u)
    contour_levels = np.linspace(np.min(r_final), np.max(r_final), 20)

    cs1 = ax1.contourf(V, U, r_final, levels=contour_levels, cmap='viridis')
    ax1.contour(V, U, r_final, levels=contour_levels, colors='white', alpha=0.3, linewidths=0.5)
    ax1.set_xlabel('v (outgoing null)')
    ax1.set_ylabel('u (ingoing null)')
    ax1.set_title('Areal Radius r(u,v) - Contours')
    plt.colorbar(cs1, ax=ax1, label='r')

    # Add horizon lines
    r_plus = params['r_plus']
    r_minus = params['r_minus']
    ax1.contour(V, U, r_final, levels=[r_minus], colors='red', linewidths=2,
               linestyles='--')
    ax1.contour(V, U, r_final, levels=[r_plus], colors='orange', linewidths=2,
               linestyles='--')

    # Mass with overlaid radius contours
    im2 = ax2.pcolormesh(v, u, m_final, shading='auto', cmap='RdBu_r')
    ax2.contour(V, U, r_final, levels=[r_minus, r_plus], colors=['red', 'orange'],
               linewidths=2, linestyles='--')
    ax2.set_xlabel('v (outgoing null)')
    ax2.set_ylabel('u (ingoing null)')
    ax2.set_title('Mass m(u,v) with Horizon Contours')
    plt.colorbar(im2, ax=ax2, label='m')

    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='orange', linestyle='--', linewidth=2, label=f'r+ = {r_plus:.3f}'),
        Line2D([0], [0], color='red', linestyle='--', linewidth=2, label=f'r- = {r_minus:.3f}')
    ]
    ax2.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def plot_wheeler_dewitt_action(results: dict, save_path: str = 'wheeler_dewitt_action.png'):
    """
    Plot the Wheeler-DeWitt action and related quantities over the evolution.

    This visualizes:
    1. Total gravitational action vs time
    2. Spacetime volume vs time
    3. Kretschmann scalar (curvature invariant) heatmap
    4. Action density heatmap
    """
    u = results['u']
    v = results['v']
    params = results['params']

    # Check if WDW data is available
    if 'wdw_action_history' not in results or not results['wdw_action_history']:
        print("Wheeler-DeWitt action data not found. Re-run simulation.")
        return

    wdw_history = results['wdw_action_history']

    # Extract time series data
    steps = np.arange(len(wdw_history)) * 5  # Assuming save_every=5
    total_actions = [w['total_action'] for w in wdw_history]
    eh_actions = [w['einstein_hilbert_action'] for w in wdw_history]
    em_actions = [w['em_action'] for w in wdw_history]
    scalar_actions = [w['scalar_action'] for w in wdw_history]
    spacetime_volumes = [w['spacetime_volume'] for w in wdw_history]
    wdw_volumes = [w['wdw_volume'] for w in wdw_history]
    kretschmann_max = [w['kretschmann_max'] for w in wdw_history]
    ricci_avg = [w['ricci_scalar_avg'] for w in wdw_history]

    # Get final state densities
    final_wdw = wdw_history[-1]
    action_density = final_wdw['action_density']
    kretschmann = final_wdw['kretschmann']

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1])

    # Plot 1: Total Action vs Time
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(steps, total_actions, 'b-', linewidth=2, label='Total Action')
    ax1.plot(steps, eh_actions, 'g--', linewidth=1.5, label='Einstein-Hilbert')
    ax1.plot(steps, em_actions, 'r:', linewidth=1.5, label='Electromagnetic')
    ax1.plot(steps, scalar_actions, 'm-.', linewidth=1.5, label='Scalar Field')
    ax1.set_xlabel('Evolution Step')
    ax1.set_ylabel('Action')
    ax1.set_title('Gravitational Action Components vs Time')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Volumes vs Time
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.semilogy(steps, spacetime_volumes, 'b-', linewidth=2, label='Spacetime Volume')
    ax2.semilogy(steps, wdw_volumes, 'r--', linewidth=2, label='WDW Volume')
    ax2.set_xlabel('Evolution Step')
    ax2.set_ylabel('Volume')
    ax2.set_title('Spacetime and Wheeler-DeWitt Volumes')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Kretschmann Scalar (Max) vs Time
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.semilogy(steps, kretschmann_max, 'r-', linewidth=2)
    ax3.set_xlabel('Evolution Step')
    ax3.set_ylabel('max(K)')
    ax3.set_title('Maximum Kretschmann Scalar vs Time\n(Curvature Invariant)')
    ax3.grid(True, alpha=0.3)

    # Add annotation about curvature divergence
    ax3.text(0.95, 0.95, f'Final max(K) = {kretschmann_max[-1]:.2e}',
             transform=ax3.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 4: Average Ricci Scalar vs Time
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(steps, ricci_avg, 'g-', linewidth=2)
    ax4.set_xlabel('Evolution Step')
    ax4.set_ylabel('Average R')
    ax4.set_title('Average Ricci Scalar vs Time')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)

    # Plot 5: Action Density Heatmap
    ax5 = fig.add_subplot(gs[2, 0])
    im5 = ax5.pcolormesh(v, u, action_density, shading='auto', cmap='RdBu_r')
    ax5.set_xlabel('v (outgoing null)')
    ax5.set_ylabel('u (ingoing null)')
    ax5.set_title('Action Density (Final State)')
    plt.colorbar(im5, ax=ax5, label='Action Density')

    # Plot 6: Kretschmann Scalar Heatmap
    ax6 = fig.add_subplot(gs[2, 1])
    # Use log scale for Kretschmann since it spans many orders of magnitude
    kretschmann_plot = np.log10(np.maximum(kretschmann, 1e-10))
    im6 = ax6.pcolormesh(v, u, kretschmann_plot, shading='auto', cmap='hot')
    ax6.set_xlabel('v (outgoing null)')
    ax6.set_ylabel('u (ingoing null)')
    ax6.set_title('log₁₀(Kretschmann Scalar) - Final State')
    plt.colorbar(im6, ax=ax6, label='log₁₀(K)')

    # Add parameters text
    param_text = (f"Black Hole: M={params['M']}, Q={params['Q']}\n"
                  f"r+ = {params['r_plus']:.4f}, r- = {params['r_minus']:.4f}\n"
                  f"Final Action = {total_actions[-1]:.4f}")
    fig.text(0.02, 0.02, param_text, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {save_path}")
    plt.close()


def main():
    """Load results and generate all plots"""
    print("Loading simulation results...")
    try:
        results = load_results()
    except FileNotFoundError:
        print("Error: simulation_results.pkl not found.")
        print("Please run simulation.py first.")
        return

    print(f"Loaded {len(results['m_history'])} snapshots")
    print(f"Grid size: {results['r_history'][0].shape}")
    print(f"Parameters: M={results['params']['M']}, Q={results['params']['Q']}")

    # Generate plots
    print("\nGenerating mass inflation heatmap...")
    plot_mass_heatmap(results)

    print("Generating field evolution plots...")
    plot_field_evolution(results)

    print("Generating radius contour plots...")
    plot_radius_contours(results)

    print("Generating Wheeler-DeWitt action plots...")
    plot_wheeler_dewitt_action(results)

    print("\nAll plots generated successfully!")

    # Summary statistics
    m_final = results['m_history'][-1]
    print(f"\nFinal state statistics:")
    print(f"  Max mass: {np.max(m_final):.6f}")
    print(f"  Min mass: {np.min(m_final):.6f}")
    print(f"  Mass range: {np.max(m_final) - np.min(m_final):.6f}")

    # Check for mass inflation signature
    max_masses = [np.max(np.abs(m)) for m in results['m_history']]
    if max_masses[-1] > 2 * max_masses[0]:
        print(f"\n*** MASS INFLATION OBSERVED ***")
        print(f"  Initial max|m|: {max_masses[0]:.6f}")
        print(f"  Final max|m|: {max_masses[-1]:.6f}")
        print(f"  Growth factor: {max_masses[-1]/max_masses[0]:.2f}x")


if __name__ == "__main__":
    main()
