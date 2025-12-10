import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.stats import multivariate_normal

xy_min, xy_max = 0.0, 10.0

N = 5

np.random.seed(42)
rand_positions = np.random.uniform(xy_min + 1, xy_max - 1, size=(N, 2))

# density function, phi_q
def density(q, peaks=None):
    if peaks is None:
        peaks = [(3, 3), (5, 5), (7, 7)]#peak points of density
    
    q = np.atleast_2d(q)
    phi_q = np.zeros(q.shape[0])
    sigma = 2.0  #we can consider this the width of a sidewalk path
    
    for peak in peaks:
        #squared distance from the point q, euclidean distance formula
        dist_sq = (q[:, 0] - peak[0])**2 + (q[:, 1] - peak[1])**2
        #gaussian bell curve function
        phi_q += np.exp(-dist_sq / (2 * sigma**2))
    return phi_q if len(phi_q) > 1 else phi_q[0]

   
#print(rand_positions)
#print(density([5,5]))
#print(density([3,3]))

#fokker planck application, no heat source -------------------------
class HeatField:
    def __init__(self, grid_size=50, bounds=(0, 10), diffusion=0.05,
                 cooling_strength=0.3, cooling_radius=1.5, hotspots=None):
        
        self.grid_size = grid_size
        self.bounds = bounds
        self.diffusion = diffusion
        self.cooling_strength = cooling_strength
        self.cooling_radius = cooling_radius
        
        #spatial grid
        x = np.linspace(bounds[0], bounds[1], grid_size)
        y = np.linspace(bounds[0], bounds[1], grid_size)
        self.xx, self.yy = np.meshgrid(x, y)
        self.dx = x[1] - x[0]
        
        #hot locations (same as density peaks)
        if hotspots is None:
            self.hotspots = [(3, 3), (5, 5), (7, 7)]
        else:
            self.hotspots = hotspots
        
        #initialize with pre-existing heat distribution
        self.phi = self._create_initial_heat()
        self.initial_phi = self.phi.copy()
    
    def _create_initial_heat(self): #initial environment heat
        phi = np.zeros((self.grid_size, self.grid_size))
        sigma = 2.0  # same as density function
        
        for (hx, hy) in self.hotspots:
            dist_sq = (self.xx - hx)**2 + (self.yy - hy)**2
            phi += np.exp(-dist_sq / (2 * sigma**2))
        
        phi += 0.1  # background heat
        return phi
    
    def get_cooling_term(self, robot_positions): #robot cooling
        C = np.zeros_like(self.phi)
        
        if len(robot_positions) == 0:
            return C
        
        for pos in robot_positions:
            dist_sq = (self.xx - pos[0])**2 + (self.yy - pos[1])**2
            #gaussian dist for robot cooling effect, r is the cooling radius around the robot
            cooling_gauss = np.exp(-dist_sq / (2 * self.cooling_radius**2))
            #this is thw whole cooling term, robot cooling proportional to current heat
            C += self.cooling_strength * cooling_gauss * self.phi
        
        return C
    
    def laplacian(self, field):
        lap = np.zeros_like(field)
        lap[1:-1, 1:-1] = (
            field[2:, 1:-1] + field[:-2, 1:-1] +
            field[1:-1, 2:] + field[1:-1, :-2] -
            4 * field[1:-1, 1:-1]
        ) / (self.dx**2)
        
        #boundary conditions
        lap[0, :] = lap[1, :]
        lap[-1, :] = lap[-2, :]
        lap[:, 0] = lap[:, 1]
        lap[:, -1] = lap[:, -2]
        
        return lap
    
    def step(self, robot_positions, dt=0.05): #advances eqn forward
        diffusion_term = self.diffusion * self.laplacian(self.phi)
        cooling_term = self.get_cooling_term(robot_positions)
        
        self.phi += dt * (diffusion_term - cooling_term)
        self.phi = np.maximum(self.phi, 0)  # keep non-negative
    
    def density_at(self, q):
        q = np.atleast_2d(q)
        
        x_idx = (q[:, 0] - self.bounds[0]) / self.dx
        y_idx = (q[:, 1] - self.bounds[0]) / self.dx
        
        x_idx = np.clip(x_idx, 0, self.grid_size - 1.001)
        y_idx = np.clip(y_idx, 0, self.grid_size - 1.001)
        
        x0 = x_idx.astype(int)
        y0 = y_idx.astype(int)
        x1 = np.minimum(x0 + 1, self.grid_size - 1)
        y1 = np.minimum(y0 + 1, self.grid_size - 1)
        
        wx = x_idx - x0
        wy = y_idx - y0
        
        values = (
            self.phi[y0, x0] * (1 - wx) * (1 - wy) +
            self.phi[y0, x1] * wx * (1 - wy) +
            self.phi[y1, x0] * (1 - wx) * wy +
            self.phi[y1, x1] * wx * wy
        )
        
        return values if len(values) > 1 else values[0]
    
    def total_heat(self):
        return self.phi.sum() * self.dx**2


#voronoi cell creation-----------------------

def get_voronoi_cells(rand_positions, bound):

    xy_min, xy_max = bound

    #create a bound around the region of interest
    ext_region = list(rand_positions)

    for p in rand_positions:
        ext_region.append([2*xy_min - p[0], p[1]])
        ext_region.append([2*xy_max - p[0], p[1]])
        ext_region.append([p[0], 2*xy_min - p[1]])
        ext_region.append([p[0], 2*xy_max - p[1]])

    ext_region = np.array(ext_region)

    vor_calc = Voronoi(ext_region)

    #reformatting the Vornnoi calc to understand the polygons

    #extract cells for original points only
    cells = []
    for i in range(len(rand_positions)):
        region_idx = vor_calc.point_region[i]
        region = vor_calc.regions[region_idx]
            
    #vertices of this region
        if -1 not in region and len(region) > 0:
            polygon = vor_calc.vertices[region]
            polygon = np.clip(polygon, xy_min, xy_max)            
            cells.append(polygon)
        else:
            cells.append(np.array([[xy_min, xy_min], [xy_max, xy_min], 
                [xy_max, xy_max], [xy_min, xy_max]]))
        
    return cells


#testing
bound = (xy_min, xy_max)
cells = get_voronoi_cells(rand_positions, bound)
print("Number of cells:", len(cells))
#for i, cell in enumerate(cells):
#    print(f"Robot {i} cell has {len(cell)} vertices")

#mass and centroid calculation

def points_in_polygon(points, polygon):
    n = len(polygon)
    inside = np.zeros(len(points), dtype=bool)
    
    for i, (px, py) in enumerate(points):
        j = n - 1
        for k in range(n):
            xi, yi = polygon[k]
            xj, yj = polygon[j]
            
            if ((yi > py) != (yj > py)) and \
               (px < (xj - xi) * (py - yi) / (yj - yi + 1e-10) + xi):
                inside[i] = not inside[i]
            j = k
    
    return inside


def compute_mass_centroid(cell_vertices, density_func, n_samples=1000):
    if len(cell_vertices) < 3:
        return 0.0, cell_vertices.mean(axis=0)
    
    #bounding box of cell
    min_xy = cell_vertices.min(axis=0)
    max_xy = cell_vertices.max(axis=0)
    
    #sample points in bounding box
    samples = np.random.uniform(min_xy, max_xy, size=(n_samples, 2))
    
    #keeping points only inside the polygon
    inside = points_in_polygon(samples, cell_vertices)
    samples_inside = samples[inside]
    
    if len(samples_inside) == 0:
        return 0.0, cell_vertices.mean(axis=0)
    
    #density at each interior point
    phi_values = np.atleast_1d(density_func(samples_inside))
    
    #mass calculation
    cell_area = (max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1])
    fraction_inside = len(samples_inside) / n_samples
    mass = cell_area * fraction_inside * phi_values.mean()
    
    #centroid calcualtion
    if mass > 1e-10:
        centroid = np.average(samples_inside, weights=phi_values, axis=0)
    else:
        centroid = cell_vertices.mean(axis=0)
    
    return mass, centroid

#test mass and centroid
#print("\nMass and Centroid for each robot:")
#for i, cell in enumerate(cells):
#    mass, centroid = compute_mass_centroid(cell, density)
#    print(f"Robot {i}: mass={mass:.3f}, centroid=({centroid[0]:.2f}, {centroid[1]:.2f})")
#    print(f"          position=({rand_positions[i][0]:.2f}, {rand_positions[i][1]:.2f})")


#lloyd's control law ------------------------

def lloyd_controller(positions, bounds, density_func, gain=0.3):
    #voronoi cells
    cells = get_voronoi_cells(positions, bounds)
    
    velocities = np.zeros_like(positions)
    centroids = []
    
    for i, cell in enumerate(cells):
        # Compute centroid of this cell
        mass, centroid = compute_mass_centroid(cell, density_func)
        centroids.append(centroid)
        
        # Control law: move toward centroid
        velocities[i] = gain * (centroid - positions[i])
    
    return velocities, centroids, cells

#print("\n--- Lloyd Controller Test ---")
#velocities, centroids, cells = lloyd_controller(rand_positions, bound, density)

#for i in range(N):
#    print(f"Robot {i}:")
#    print(f"  Position: ({rand_positions[i][0]:.2f}, {rand_positions[i][1]:.2f})")
#    print(f"  Centroid: ({centroids[i][0]:.2f}, {centroids[i][1]:.2f})")
#    print(f"  Velocity: ({velocities[i][0]:.2f}, {velocities[i][1]:.2f})")

#need to visualize the robots moving over time ---------------------

# initial heat map
def plot_initial_heat(field, peaks=None):
    """Plot the initial heat distribution before robots start cooling."""
    if peaks is None:
        peaks = [(3, 3), (5, 5), (7, 7)]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    #plot the initial heat field
    contour = ax.contourf(field.xx, field.yy, field.initial_phi, levels=20, alpha=0.6, cmap='hot')
    
    # Colorbar
    densitybar = plt.colorbar(contour, ax=ax)
    densitybar.set_label('Heat Density φ(q)', fontsize=12)
    
    # Mark the hotspots
    for peak in peaks:
        ax.scatter(peak[0], peak[1], c='green', s=300, marker='*', 
                   linewidth=2, zorder=5, label='Heat Source')
    
    # Plot initial robot positions
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    cooling_radius = field.cooling_radius
    for i in range(N):
        #robot cooling radius circle (dashed outline)
        circle = plt.Circle((rand_positions[i, 0], rand_positions[i, 1]), 
                            cooling_radius, fill=True, 
                            facecolor=colors[i % len(colors)], alpha=0.2,
                            edgecolor=colors[i % len(colors)], linestyle='--', 
                            linewidth=2)
        ax.add_patch(circle)
        
        #robot marker
        ax.scatter(rand_positions[i, 0], rand_positions[i, 1], 
                   c=colors[i % len(colors)], s=200, marker='s', 
                   edgecolors='black', linewidth=2, zorder=6, label=f'Robot {i}')
    
    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    ax.set_aspect('equal')
    ax.set_title('Initial Heat Distribution (Peak Afternoon)', fontsize=14)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.legend(loc='upper left', fontsize=9)
    
    plt.tight_layout()
    plt.show()


#
def simulate_coverage(n_steps=200, dt=0.3): #need to ensure step size large enough to see convergence
    positions = rand_positions.copy()
    bound = (xy_min, xy_max)

    field = HeatField(
        grid_size=50,
        bounds=bound,
        diffusion=0.05,
        cooling_strength=0.3,
        cooling_radius=1.5
    )
    
    initial_heat = field.total_heat()
    print(f"Initial total heat: {initial_heat:.2f}")
    indivi_centroid_dist = [[] for _ in range (N)]

    history = [positions.copy()]
    
    heat_history = [field.total_heat()]  #track heat over time
    
    for step in range(n_steps):
        for _ in range(5):  # multiple substeps for stability
            field.step(positions, dt=0.05)
       
        # Compute control
        velocities, centroids, cells = lloyd_controller(positions, bound, field.density_at)
        centroids_arr = np.array(centroids)
        distances = np.linalg.norm(positions - centroids_arr, axis=1)
        for i in range(N):
            indivi_centroid_dist[i].append(distances[i])

        # Update positions
        positions = positions + dt * velocities
        
        # Keep robots inside bounds
        positions = np.clip(positions, xy_min + 0.1, xy_max - 0.1)
        
        history.append(positions.copy())
        heat_history.append(field.total_heat())

        if step % 20 == 0: #need to ensure step size large enough to see convergence
            reduction = (1 - field.total_heat() / initial_heat) * 100
            max_vel = np.max(np.linalg.norm(velocities, axis=1))
            print(f"Step {step}: max velocity = {max_vel:.4f}")
    
    return history, cells, centroids, field, heat_history, indivi_centroid_dist

def plot_coverage(history, cells, centroids, field, heat_history, peaks=None):
    if peaks is None:
        peaks = [(3, 3), (5,5), (7, 7)]#need to copy peak points here to see in plot
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax = axes[0]

    #plotting the density as the background
    #xx, yy = np.meshgrid(np.linspace(xy_min, xy_max, 100),
    #                     np.linspace(xy_min, xy_max, 100))
    #zz = density(np.column_stack([xx.ravel(), yy.ravel()]))
    #zz = zz.reshape(xx.shape)
    contour = ax.contourf(field.xx, field.yy, field.phi, levels=20, alpha=0.5, cmap='hot')
    
    #adding a colorbar for the density
    densitybar = plt.colorbar(contour, ax=ax)
    densitybar.set_label('Heat Density Field φ(q)', fontsize=12)

    #plotting Voronoi cells
    for cell in cells:
        if len(cell) >= 3:
            # Sort vertices to draw polygon correctly
            center = cell.mean(axis=0)
            angles = np.arctan2(cell[:, 1] - center[1], cell[:, 0] - center[0])
            cell_sorted = cell[np.argsort(angles)]
            polygon = plt.Polygon(cell_sorted, fill=False, edgecolor='blue', linewidth=2)
            ax.add_patch(polygon)
    
    #plot the trail of the robots over time to see their convergence
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    history_arr = np.array(history)  # shape: (n_steps, N, 2)
    
    #get the cooling radius
    cooling_radius = field.cooling_radius
    #plotting the robot's path
    for i in range(N):
        #robot trajectory, for robot i
        traj_x = history_arr[:, i, 0]
        traj_y = history_arr[:, i, 1]
        
        #robot convergence trail
        ax.plot(traj_x, traj_y, c=colors[i % len(colors)], linewidth=2, alpha=0.7, label=f'Robot {i} path')
        #robot start position
        ax.scatter(traj_x[0], traj_y[0], c=colors[i % len(colors)], s=100, marker='o', edgecolors='black')
        #robot end position
        ax.scatter(traj_x[-1], traj_y[-1], c=colors[i % len(colors)], s=200, marker='s', edgecolors='black')
        #cooling radius circle at final position (filled, semi-transparent)
        circle = plt.Circle((traj_x[-1], traj_y[-1]), cooling_radius, 
                            fill=True, facecolor=colors[i % len(colors)], 
                            alpha=0.2, edgecolor=colors[i % len(colors)], 
                            linestyle='-', linewidth=2)
        ax.add_patch(circle)


    #plot centroid of cell
    centroids_arr = np.array(centroids)
    ax.scatter(centroids_arr[:, 0], centroids_arr[:, 1], c='black', marker='x', s=100, zorder=5, label='Centroids')
    
    #mark the density peaks to be clearly visual
    for peak in peaks:
        ax.scatter(peak[0], peak[1], c='green', s=200, marker='*', linewidth=2, zorder=5)
    
    #plot labels, limits, title, and legend
    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    ax.set_aspect('equal')
    ax.legend(loc='upper right')
    ax.set_title('Voronoi Coverage Control')
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    #plt.show()

    # --- right plot: Heat reduction over time ---
    ax2 = axes[1]
    ax2.plot(heat_history, 'b-', linewidth=2)
    ax2.axhline(y=heat_history[0], color='r', linestyle='--', alpha=0.5, label='Initial heat')
    ax2.axhline(y=heat_history[-1], color='g', linestyle='--', alpha=0.5, label='Final heat')
    #ax2.fill_between(range(len(heat_history)), heat_history, heat_history[0], 
    #                 alpha=0.3, color='green', label='Heat removed')
    ax2.set_xlabel('Simulation Step')
    ax2.set_ylabel('Total Heat')
    ax2.set_title('Decrease in Heat Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    reduction = (1 - heat_history[-1]/heat_history[0]) * 100
    #ax2.text(0.95, 0.95, f'Heat reduced by {reduction:.1f}%',
    #         transform=ax2.transAxes, ha='right', va='top',
    #         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
    #         fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_convergence(indivi_centroid_dist):
    """Plot distance from each robot to its Voronoi centroid."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    for i in range(N):
        ax.plot(indivi_centroid_dist[i], c=colors[i % len(colors)], 
                linewidth=1.5, label=f'Robot {i}', alpha=0.8)
    
    ax.set_xlabel('Simulation Step', fontsize=11)
    ax.set_ylabel('Distance to Centroid', fontsize=11)
    ax.set_title('Distance from Each Robot to Its Voronoi Centroid', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


#running animation
from matplotlib.animation import FuncAnimation

def animate_coverage(n_steps=200, dt=0.3, interval=50):
    positions = rand_positions.copy()
    bound = (xy_min, xy_max)
    
    field = HeatField(
        grid_size=50,
        bounds=bound,
        diffusion=0.05,
        cooling_strength=0.3,
        cooling_radius=1.5
    )
    
    cooling_radius = field.cooling_radius
    initial_heat = field.total_heat()
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    # Set up the figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax1 = axes[0]  # Heat field plot
    ax2 = axes[1]  # Heat over time plot
    
    # Initialize heat history
    heat_history = [field.total_heat()]
    
    # Initial heat field plot
    contour = ax1.contourf(field.xx, field.yy, field.phi, levels=20, alpha=0.6, cmap='hot')
    cbar = plt.colorbar(contour, ax=ax1)
    cbar.set_label('Heat Density φ(q)', fontsize=12)
    
    # Initialize robot markers and circles
    robot_markers = []
    robot_circles = []
    trajectory_lines = []
    trajectories = [[] for _ in range(N)]  # Store trajectory points
    
    voronoi_lines = [] #adding so we can see the changes to the voronoi cell
    centroid_scatter = None

    for i in range(N):
        # Trajectory line
        line, = ax1.plot([], [], c=colors[i % len(colors)], linewidth=1.5, alpha=0.5)
        trajectory_lines.append(line)
        
        # Cooling radius circle
        circle = plt.Circle((positions[i, 0], positions[i, 1]), cooling_radius,
                           fill=True, facecolor=colors[i % len(colors)], alpha=0.2,
                           edgecolor=colors[i % len(colors)], linewidth=2)
        ax1.add_patch(circle)
        robot_circles.append(circle)
        
        # Robot marker
        marker = ax1.scatter(positions[i, 0], positions[i, 1], 
                            c=colors[i % len(colors)], s=150, marker='s',
                            edgecolors='black', linewidth=2, zorder=6)
        robot_markers.append(marker)
        
        # Initialize trajectory
        trajectories[i].append(positions[i].copy())
    
    # Plot hotspots
    for peak in field.hotspots:
        ax1.scatter(peak[0], peak[1], c='green', s=300, marker='*',
                   linewidth=2, zorder=5)
    
    ax1.set_xlim(xy_min, xy_max)
    ax1.set_ylim(xy_min, xy_max)
    ax1.set_aspect('equal')
    ax1.set_xlabel('X', fontsize=12)
    ax1.set_ylabel('Y', fontsize=12)
    title = ax1.set_title('Step 0 | Heat: {:.2f}'.format(field.total_heat()), fontsize=12)
    
    # Heat over time plot
    heat_line, = ax2.plot([], [], 'b-', linewidth=2)
    ax2.axhline(y=initial_heat, color='r', linestyle='--', alpha=0.5, label='Initial heat')
    ax2.set_xlim(0, n_steps)
    ax2.set_ylim(0, initial_heat * 1.1)
    ax2.set_xlabel('Simulation Step', fontsize=12)
    ax2.set_ylabel('Total Heat', fontsize=12)
    ax2.set_title('Heat Reduction Over Time', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Text for heat reduction percentage
    reduction_text = ax2.text(0.95, 0.85, '', transform=ax2.transAxes, 
                              ha='right', va='top', fontsize=12, fontweight='bold',
                              bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    def init(): #initialize
        return robot_markers + robot_circles + trajectory_lines + [heat_line, title, reduction_text]
    
    def update(frame): #update each frame
        nonlocal positions, contour
        
        # Evolve heat field
        for _ in range(5):
            field.step(positions, dt=0.05)
        
        # Compute control
        velocities, centroids, cells = lloyd_controller(positions, bound, field.density_at)
        
        ##################this allows us to see the cells update real time
        nonlocal centroid_scatter
        for line in voronoi_lines:
            line.remove()
        voronoi_lines.clear()
        if centroid_scatter is not None:
            centroid_scatter.remove()

        # Draw Voronoi cells:
        for cell in cells:
            if len(cell) >= 3:
                center = cell.mean(axis=0)
                angles = np.arctan2(cell[:, 1] - center[1], cell[:, 0] - center[0])
                cell_sorted = cell[np.argsort(angles)]
                cell_closed = np.vstack([cell_sorted, cell_sorted[0]])
                line, = ax1.plot(cell_closed[:, 0], cell_closed[:, 1], 'b-', linewidth=2, alpha=0.7)
                voronoi_lines.append(line)

        # Draw centroids:
        centroids_arr = np.array(centroids)
        centroid_scatter = ax1.scatter(centroids_arr[:, 0], centroids_arr[:, 1], 
                                c='black', marker='x', s=150, linewidth=3, zorder=7)
        #this is the end of the portion of code that draws the cells and centroids real time.

        # Update positions
        positions = positions + dt * velocities
        positions = np.clip(positions, xy_min + 0.1, xy_max - 0.1)
        
        # Store heat
        heat_history.append(field.total_heat())
        
        # Update heat field contour (remove old, draw new)
        for c in contour.collections:
            c.remove()
        contour = ax1.contourf(field.xx, field.yy, field.phi, levels=20, alpha=0.6, cmap='hot')
        
        # Update robot positions and circles
        for i in range(N):
            # Update marker position
            robot_markers[i].set_offsets([positions[i, 0], positions[i, 1]])
            
            # Update circle position
            robot_circles[i].center = (positions[i, 0], positions[i, 1])
            
            # Update trajectory
            trajectories[i].append(positions[i].copy())
            traj_arr = np.array(trajectories[i])
            trajectory_lines[i].set_data(traj_arr[:, 0], traj_arr[:, 1])
        
        # Update heat history plot
        heat_line.set_data(range(len(heat_history)), heat_history)
        
        # Update title and reduction text
        reduction = (1 - field.total_heat() / initial_heat) * 100
        title.set_text(f'Step {frame + 1} | Heat: {field.total_heat():.2f}')
        reduction_text.set_text(f'Reduced: {reduction:.1f}%')
        
        return robot_markers + robot_circles + trajectory_lines + [heat_line, title, reduction_text]
    
    # Create animation
    anim = FuncAnimation(fig, update, frames=n_steps, init_func=init,
                        interval=interval, blit=False, repeat=False)
    
    plt.show()
    
    return anim

#running the simulation
print("\n--- Running Coverage Simulation ---")

RUN_ANIMATION = True #change to false to not run
if RUN_ANIMATION:
    print("Starting real-time animation...")
    anim = animate_coverage(n_steps=200, dt=0.3, interval=50)
    field = HeatField(
            grid_size=50,
            bounds=(xy_min, xy_max),
            diffusion=0.05,
            cooling_strength=0.3,
            cooling_radius=1.5
        )
else:
    field = HeatField(
        grid_size=50,
        bounds=(xy_min, xy_max),
        diffusion=0.05,
        cooling_strength=0.3,
        cooling_radius=1.5
    )
plot_initial_heat(field)

history, final_cells, final_centroids, field, heat_history , indivi_centroid_dist= simulate_coverage(n_steps=200)

print("Done!")

#final plot with robot paths
plot_coverage(history, final_cells, final_centroids, field, heat_history)
plot_convergence(indivi_centroid_dist)


print(f"\nInitial heat: {heat_history[0]:.2f}")
print(f"Final heat:   {heat_history[-1]:.2f}")
print(f"Reduction:    {(1 - heat_history[-1]/heat_history[0])*100:.1f}%")