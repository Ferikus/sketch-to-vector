import numpy as np


class StronginMethod:
    def __init__(self, r, eps, max_iter):
        self.r = r  # reliability coefficient
        self.eps = eps  # for stop criteria by accuracy
        self.max_iter = max_iter  # for stop criteria by max iteration

        # working arrays
        self.x_pts = []  # tried points
        self.z_vals = []  # function values in tried points

        # history arrays on chronological order (for plotting)
        self.history_x = []
        self.history_z = []

        # result
        self.best_x = None  # the minimum
        self.best_z = None  # minimal error
        self.accuracy = None  # accuracy in the end
        self.iters_used = None  # total amount of used iterations

    def minimize(self, func, a, b):
        """Find min of a function on [a, b]"""
        # check edges of the line segment
        self.x_pts = [float(a), float(b)]
        self.z_vals = [func(a), func(b)]
        self.history_x = [float(a), float(b)]
        self.history_z = [self.z_vals[0], self.z_vals[1]]

        iteration = 0
        while iteration < self.max_iter:
            n = len(self.x_pts)

            # assess lipschitz constant
            M = 0.0
            for j in range(1, n):
                dx = self.x_pts[j] - self.x_pts[j - 1]
                dz = abs(self.z_vals[j] - self.z_vals[j - 1])
                M = max(M, dz / dx)

            # parameter m - hypothetical rate of error decrease
            m = self.r * M if M > 0 else 1.0

            # calculate Rs for each interval
            R = []
            for j in range(1, n):
                dx = self.x_pts[j] - self.x_pts[j - 1]
                dz = abs(self.z_vals[j] - self.z_vals[j - 1])
                R.append(m * dx + dz ** 2 / (m * dx) - 2 * (self.z_vals[j] + self.z_vals[j - 1]))

            # find minimal R interval [i-1, i]
            t = np.argmax(R) + 1

            # check stop criteria
            best_dx = self.x_pts[t] - self.x_pts[t - 1]
            if best_dx < self.eps:
                break

            # new point
            dz = self.z_vals[t] - self.z_vals[t - 1]
            x_new = 0.5 * (self.x_pts[t] + self.x_pts[t - 1]) - dz / (2 * m)
            z_new = func(x_new)

            insert_idx = np.searchsorted(self.x_pts, x_new)
            self.x_pts.insert(insert_idx, x_new)
            self.z_vals.insert(insert_idx, z_new)

            self.history_x.append(x_new)
            self.history_z.append(z_new)

            iteration += 1

        best_idx = np.argmin(self.z_vals)
        self.best_x = self.x_pts[best_idx]
        self.best_z = self.z_vals[best_idx]
        self.iters_used = iteration
        self.accuracy = best_dx
        return self.best_x, self.best_z
