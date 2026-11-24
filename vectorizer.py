import numpy as np
import matplotlib.pyplot as plt
import cv2 as cv

from strongin import StronginMethod


def show_image(image, title="Preview", max_dim=800):
    h, w = image.shape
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
    # need to make this go from point to point of data
    # return norm_error, max_error and max_error_idx
    errors = np.linalg.norm(exp_data - obs_data, axis=1)
    norm_error = np.linalg.norm(errors)
    max_error_idx = np.argmax(errors)
    max_error = errors[max_error_idx]
    return norm_error, max_error, max_error_idx


def extract_sketch_paths(skel):
    # trace pixel chains along the skeleton without cutting strokes
    skel_pts = set(zip(*np.where(skel > 0)))  # O(1) instead of O(N) for finding element
    if not skel_pts:
        return []

    paths = []
    visited = set()
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    # find endpoints (pixels with 1 neighbor) to start paths from line ends
    endpoints = []
    for y, x in skel_pts:
        count = sum((y + dy, x + dx) in skel_pts for dy, dx in nbrs)
        if count == 1:
            endpoints.append((y, x))

    start_candidates = endpoints + [pt for pt in skel_pts if pt not in set(endpoints)]

    for start in start_candidates:
        if start in visited:
            continue

        path = [start]
        visited.add(start)
        curr = start

        while True:
            y, x = curr
            next_pt = None
            for dy, dx in nbrs:
                candidate = (y + dy, x + dx)
                if candidate in skel_pts and candidate not in visited:
                    next_pt = candidate
                    break
            if next_pt is None:
                break
            visited.add(next_pt)
            path.append(next_pt)
            curr = next_pt

        if len(path) > 1:
            # (row, col) to (x, y)
            paths.append(np.array([[p[1], p[0]] for p in path], dtype=np.float64))

    return paths


def process_image(img_path, max_error, min_sketch_len, r, eps, max_iter, log_fn, table, optimizers):
    optimizers.clear()  # clear the old data
    data = np.fromfile(img_path, dtype=np.uint8)  # load by bytes
    img = cv.imdecode(data, cv.IMREAD_GRAYSCALE)  # decode (picks right decoder automatically)
    if img is None:
        log_fn("Error: Failed to load image.")
        return

    log_fn(f"Loaded image: {img_path}")
    log_fn(f"Resolution: {img.shape[1]}x{img.shape[0]}")

    # noise removal
    img = cv.GaussianBlur(img, (5, 5), 0)

    # keep a constant scale (othewise needs adaptive binarization
    max_dim = 1000
    h, w = img.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv.resize(img, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)

    show_image(img, "Smoothed Input")

    # binarization via gaussian threshold
    th = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 21, 12)
    th = cv.bitwise_not(th)

    # closing to bridge gaps
    close_kernel = cv.getStructuringElement(cv.MORPH_RECT, (4, 4))
    th = cv.morphologyEx(th, cv.MORPH_CLOSE, close_kernel)
    show_image(th, "Binarization")

    # skeletonize
    skel = np.zeros(th.shape, dtype=np.uint8)
    element = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))

    while True:
        open_m = cv.morphologyEx(th, cv.MORPH_OPEN, element)
        temp = cv.subtract(th, open_m)
        eroded = cv.erode(th, element)
        skel = cv.bitwise_or(skel, temp)
        th = eroded.copy()
        if cv.countNonZero(th) == 0:
            break

    show_image(skel, "Skeletonization")

    curves_count = 0
    accepted_errors = []
    total_strongin_evals = 0

    plt.figure()

    def fit_bezier_segment(sketch):
        nonlocal optimizers, curves_count, total_strongin_evals

        sketch_len = len(sketch)

        pt0 = sketch[0]
        pt3 = sketch[-1]

        # deviation vectors for later
        deviation = min(5, sketch_len - 1)
        diff0 = sketch[deviation] - sketch[0]
        norm0 = np.linalg.norm(diff0)
        v0 = diff0 / norm0 if norm0 > 0 else np.zeros(2)

        diff3 = sketch[-deviation - 1] - sketch[-1]
        norm3 = np.linalg.norm(diff3)
        v3 = diff3 / norm3 if norm3 > 0 else np.zeros(2)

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

        chord_len = np.linalg.norm(pt3 - pt0)  # take chord length to approximate the curves length for optimization

        # use Strongin Method to optimize alpha
        optimizer = StronginMethod(r=r, eps=eps, max_iter=max_iter)
        best_alpha, min_error = optimizer.minimize(obj_error_function, a=0.0, b=max(10.0, float(chord_len)))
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

            # go recursive for splits
            fit_bezier_segment(sketch[:split_idx + 1])
            fit_bezier_segment(sketch[split_idx:])
        else:
            # accepting the curve
            curves_count += 1
            optimizers.append(optimizer)
            accepted_errors.append(error)
            xs, ys = bezier[:, 0], bezier[:, 1]
            plt.plot(xs, ys)

    # extract sequential pixel paths from skeleton
    paths = extract_sketch_paths(skel)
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
        metrics = (i,
                   f"{optimizer.best_x:.10f}",
                   f"{optimizer.best_z:.10f}",
                   f"{optimizer.accuracy:.10f}",
                   optimizer.iters_used)
        table.insert("", 'end', values=metrics)

    plt.xlim(0, img.shape[1])
    plt.ylim(0, img.shape[0])
    plt.axis('equal')
    plt.gca().invert_yaxis()
    plt.title("Vectorized sketch")
    plt.show()
