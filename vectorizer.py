import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv

from strongin import StronginMethod


def show_image(image, title="Preview", max_dim=800):
    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        display_img = cv.resize(image, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)
    else:
        display_img = image
    cv.imshow(title, display_img)
    cv.waitKey(0)
    cv.destroyAllWindows()


def cubic_bezier(t, pt0, pt1, pt2, pt3):
    t = t[:, np.newaxis]  # add new axis to vectorize the function (N, 1) x (2) = (N, 2)
    return (1 - t) ** 3 * pt0 + 3 * (1 - t) ** 2 * t * pt1 + 3 * (1 - t) * t ** 2 * pt2 + t ** 3 * pt3


def calculate_error(exp_data, obs_data):
    # return norm_error, max_error and max_error_idx
    errors = np.linalg.norm(exp_data - obs_data, axis=1)
    norm_error = np.linalg.norm(errors)
    max_error_idx = np.argmax(errors)
    max_error = errors[max_error_idx]
    return norm_error, max_error, max_error_idx


def binarize_and_thin(img):
    if img.min() == img.max():
        empty = np.zeros_like(img, dtype=np.uint8)
        return empty, empty

    # auto-detect background polarity and remove anti-aliased gray halos via Otsu
    if np.mean(img) > 127:
        _, binary = cv.threshold(img, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    else:
        _, binary = cv.threshold(img, 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)

    binary_vis = (binary * 255).astype(np.uint8)

    # skeletonize via Zhang-Suen thinning to get a 1px-wide 8-connected skeleton
    skel = np.pad(binary, 1, mode="constant", constant_values=0)  # pad by 1px to avoid border checks

    while True:
        changed = False
        for step in (0, 1):
            p2 = skel[:-2, 1:-1]
            p3 = skel[:-2, 2:]
            p4 = skel[1:-1, 2:]
            p5 = skel[2:, 2:]
            p6 = skel[2:, 1:-1]
            p7 = skel[2:, :-2]
            p8 = skel[1:-1, :-2]
            p9 = skel[:-2, :-2]
            p1 = skel[1:-1, 1:-1]

            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9  # non-zero neighbors count
            a = (  # 0 -> 1 transitions around p1
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if step == 0:
                cond = (p1 == 1) & (b >= 2) & (b <= 6) & (a == 1) & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p1 == 1) & (b >= 2) & (b <= 6) & (a == 1) & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)

            if np.any(cond):
                skel[1:-1, 1:-1][cond] = 0
                changed = True

        if not changed:
            break

    return binary_vis, (skel[1:-1, 1:-1] * 255).astype(np.uint8)


def extract_sketch_paths(skel):
    # trace pixel chains along the skeleton without cutting strokes
    skel_pts = set(zip(*np.where(skel > 0)))  # O(1) instead of O(N) for finding element
    if not skel_pts:
        return []

    # orthogonal neighbors first to avoid jumping over L-corners
    nbrs = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    def get_neighbors(pt):
        y, x = pt
        return [(y + dy, x + dx) for dy, dx in nbrs if (y + dy, x + dx) in skel_pts]

    def trace_from(start, visited, prev_pt=None):
        chain = []
        curr = start
        prev = prev_pt
        while True:
            candidates = [n for n in get_neighbors(curr) if n not in visited]
            if not candidates:
                break
            if prev is not None and len(candidates) > 1:
                # pick neighbor that best continues the current stroke direction
                dy0, dx0 = curr[0] - prev[0], curr[1] - prev[1]
                norm0 = (dy0 * dy0 + dx0 * dx0) ** 0.5

                def score(cand):
                    dy1, dx1 = cand[0] - curr[0], cand[1] - curr[1]
                    norm1 = (dy1 * dy1 + dx1 * dx1) ** 0.5
                    dot = (dy0 * dy1 + dx0 * dx1) / (norm0 * norm1)
                    ortho_bonus = 0.01 if (abs(dy1) + abs(dx1) == 1) else 0.0
                    return dot + ortho_bonus

                next_pt = max(candidates, key=score)
            else:
                next_pt = candidates[0]

            visited.add(next_pt)
            chain.append(next_pt)
            prev = curr
            curr = next_pt
        return chain

    # find endpoints (pixels with 1 neighbor) to start paths from line ends
    endpoints = [pt for pt in skel_pts if len(get_neighbors(pt)) == 1]
    endpoint_set = set(endpoints)
    start_candidates = endpoints + [pt for pt in skel_pts if pt not in endpoint_set]

    visited = set()
    paths = []

    for start in start_candidates:
        if start in visited:
            continue

        visited.add(start)
        forward = trace_from(start, visited)
        # trace backward too in case tracing started in the middle of a stroke
        prev_for_back = forward[0] if forward else None
        backward = trace_from(start, visited, prev_pt=prev_for_back)

        full_path = backward[::-1] + [start] + forward

        if len(full_path) > 1:
            # connect ends to adjacent junction pixels from other branches
            full_path_set = set(full_path)
            head_nbrs = [n for n in get_neighbors(full_path[0]) if n not in full_path_set]
            if head_nbrs:
                full_path.insert(0, head_nbrs[0])

            tail_nbrs = [n for n in get_neighbors(full_path[-1]) if n not in full_path_set]
            if tail_nbrs:
                full_path.append(tail_nbrs[0])

            # (row, col) to (x, y)
            paths.append(np.array([[p[1], p[0]] for p in full_path], dtype=np.float64))

    return paths


def estimate_endpoint_tangent(pts, from_start=True, window=8):
    # average direction over first/last pixels to smooth stair-stepping noise
    n = len(pts)
    k = min(window, n - 1)
    if k <= 0:
        return np.zeros(2)
    if from_start:
        diffs = pts[1:k + 1] - pts[0]
    else:
        diffs = pts[n - 1 - k:n - 1] - pts[-1]
    tangent = np.sum(diffs, axis=0)
    norm = np.linalg.norm(tangent)
    return tangent / norm if norm > 0 else np.zeros(2)


def estimate_split_tangent(pts, split_idx, window=8):
    # symmetric tangent at split point for G1 continuity between halves
    n = len(pts)
    k = min(window, split_idx, n - 1 - split_idx)
    if k <= 0:
        return np.zeros(2)
    forward_pts = pts[split_idx + 1:split_idx + k + 1]
    backward_pts = pts[split_idx - k:split_idx][::-1]
    tangent = np.sum(forward_pts - backward_pts, axis=0)
    norm = np.linalg.norm(tangent)
    return tangent / norm if norm > 0 else np.zeros(2)


def process_image(img_path, max_error, min_sketch_len, r, eps, max_iter, log_fn, table, optimizers):
    optimizers.clear()  # clear the old data
    data = np.fromfile(img_path, dtype=np.uint8)  # load by bytes
    img = cv.imdecode(data, cv.IMREAD_GRAYSCALE)  # decode (picks right decoder automatically)
    if img is None:
        log_fn("Error: Failed to load image.")
        return

    log_fn(f"Loaded image: {img_path}")
    log_fn(f"Resolution: {img.shape[1]}x{img.shape[0]}")

    show_image(img, "Input")

    # binarization and skeletonization
    binary, skel = binarize_and_thin(img)
    show_image(binary, "Binarization")
    show_image(skel, "Skeletonization")

    # extract sequential pixel paths from skeleton
    paths = extract_sketch_paths(skel)

    # draw each extracted path in its own color for preview
    paths_vis = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    colors = [(0, 255, 0), (0, 165, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (255, 128, 0)]
    for idx, sketch in enumerate(paths):
        color = colors[idx % len(colors)]
        cv.polylines(paths_vis, [sketch.astype(np.int32)], isClosed=False, color=color, thickness=1)
    show_image(paths_vis, "Extracted Paths")

    curves_count = 0
    accepted_errors = []
    total_strongin_evals = 0

    plt.figure()

    def fit_bezier_segment(sketch, v0=None, v3=None):
        nonlocal optimizers, curves_count, total_strongin_evals

        sketch_len = len(sketch)

        pt0 = sketch[0]
        pt3 = sketch[-1]

        # deviation vectors for control handles
        if v0 is None:
            v0 = estimate_endpoint_tangent(sketch, from_start=True)
        if v3 is None:
            v3 = estimate_endpoint_tangent(sketch, from_start=False)

        # chord-length parameterization
        dists = np.linalg.norm(np.diff(sketch, axis=0), axis=1)
        total_dist = np.sum(dists)
        if total_dist > 0:
            ts = np.concatenate(([0.0], np.cumsum(dists))) / total_dist
        else:
            ts = np.linspace(0, 1, sketch_len)

        def obj_error_function(alpha):
            """Objective error function for optimizing via Strongin Method"""
            pt1 = pt0 + alpha * v0
            pt2 = pt3 + alpha * v3
            bezier = cubic_bezier(ts, pt0, pt1, pt2, pt3)
            norm_error, _, _ = calculate_error(sketch, bezier)
            return norm_error

        upper_bound = max(10.0, float(total_dist))  # arc length bounds handle length for curved strokes
        lower_bound = min(1.0, 0.05 * upper_bound)

        # use Strongin Method to optimize alpha
        optimizer = StronginMethod(r=r, eps=eps, max_iter=max_iter)
        best_alpha, _ = optimizer.minimize(obj_error_function, a=lower_bound, b=upper_bound)
        total_strongin_evals += len(optimizer.x_pts)

        pt1 = pt0 + best_alpha * v0
        pt2 = pt3 + best_alpha * v3
        bezier = cubic_bezier(ts, pt0, pt1, pt2, pt3)

        # calculate max deviation of a curve from sketch
        _, error, max_error_idx = calculate_error(sketch, bezier)

        if error > max_error and sketch_len > min_sketch_len:
            # bad curve
            split_idx = max_error_idx
            if split_idx <= 1 or split_idx >= sketch_len - 2:
                split_idx = sketch_len // 2

            # go recursive for splits with shared tangent (C0 + G1 continuity)
            t_split = estimate_split_tangent(sketch, split_idx)
            if np.linalg.norm(t_split) == 0:
                fit_bezier_segment(sketch[:split_idx + 1], v0=v0, v3=None)
                fit_bezier_segment(sketch[split_idx:], v0=None, v3=v3)
            else:
                fit_bezier_segment(sketch[:split_idx + 1], v0=v0, v3=-t_split)
                fit_bezier_segment(sketch[split_idx:], v0=t_split, v3=v3)
        else:
            # accepting the curve
            curves_count += 1
            optimizers.append(optimizer)
            accepted_errors.append(error)

            # dense t grid so curves look smooth when zooming in and meet at exact endpoints
            t_plot = np.linspace(0.0, 1.0, max(100, sketch_len * 4))
            smooth_bezier = cubic_bezier(t_plot, pt0, pt1, pt2, pt3)
            plt.plot(smooth_bezier[:, 0], smooth_bezier[:, 1])

    for sketch in paths:
        if len(sketch) < min_sketch_len:  # skip if too small (most likely outliers)
            continue
        fit_bezier_segment(sketch)

    # fill logs
    log_fn("--- OPTIMIZATION METRICS ---")
    log_fn(f"Bezier curves fitted: {curves_count}")
    log_fn(f"Total objective evaluations: {total_strongin_evals}")
    if accepted_errors:
        avg_err = np.mean(accepted_errors)
        max_dev = np.max(accepted_errors)
        log_fn(f"Mean residual error: {avg_err:.2f} px")
        log_fn(f"Max residual error: {max_dev:.2f} px")
    else:
        log_fn("No valid contours found for vectorization.")

    # clear and fill table
    table.delete(*table.get_children())
    for i, optimizer in enumerate(optimizers, start=1):
        metrics = (
            i,
            f"{optimizer.best_x:.10f}",
            f"{optimizer.best_z:.10f}",
            f"{optimizer.accuracy:.10f}",
            optimizer.iters_used,
        )
        table.insert("", "end", values=metrics)

    plt.xlim(0, img.shape[1])
    plt.ylim(0, img.shape[0])
    plt.axis("equal")
    plt.gca().invert_yaxis()
    plt.title("Vectorized sketch")
    plt.show()