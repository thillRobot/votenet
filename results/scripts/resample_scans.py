"""Resample real scans to a target surface density (points per unit^2).
Fits a Poisson surface to each scan, trims it to within one point spacing of the scan's points
(so nothing is invented beyond the scanned surface), then samples it uniformly.
usage: python resample_scans.py OUT_DIR DENSITY scan1.pcd scan2.pcd ..."""
import sys, os, numpy as np, open3d as o3d
out, dens, files = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
os.makedirs(out, exist_ok=True)
for f in files:
    pc = o3d.io.read_point_cloud(f)
    pc.remove_non_finite_points()
    nn = np.asarray(pc.compute_nearest_neighbor_distance()); s = np.median(nn)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4*s, max_nn=30))
    pc.orient_normals_towards_camera_location(np.asarray(pc.get_center())+[0,0,1e3])
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=9)
    v = o3d.geometry.PointCloud(mesh.vertices)
    mesh.remove_vertices_by_mask(np.asarray(v.compute_point_cloud_distance(pc)) > s)
    mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    area = mesh.get_surface_area(); n = int(round(dens*area))
    new = mesh.sample_points_uniformly(number_of_points=n)
    # coverage check: fraction of original points within 1.5 spacings of the resampled cloud
    d = np.asarray(pc.compute_point_cloud_distance(new)); cov = (d < 1.5*s).mean()
    name = os.path.basename(f)
    o3d.io.write_point_cloud(os.path.join(out, name), new)
    print('%-44s spacing %.3f  orig %6d pts (%.0f/unit^2)  area %6.1f  -> %6d pts  coverage %.3f' %
          (name, s, len(pc.points), len(pc.points)/max(area,1e-9), area, n, cov))
