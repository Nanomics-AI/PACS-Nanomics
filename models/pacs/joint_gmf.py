"""PACS 2.6.6rc1 默认随机缺失模型下的 GMF 和技术增量联合估计。"""
import numpy as np
from scipy.optimize import minimize


def initialize(y, offset, rank, variance):
    """先交替最小二乘，再用带惩罚的观测似然优化起点。

    Args:
        y: Study 的 log2 丰度矩阵。
        offset: 已知技术偏移。
        rank: 潜在因子数。
        variance: 各蛋白的固定噪声方差。
    """
    obs = np.isfinite(y)
    residual = y - offset
    n, p = y.shape
    # 与原版的观测支持矩阵保持相同的内存顺序，避免求和顺序改变优化起点。
    weights = np.ascontiguousarray(obs) / variance
    mu = np.divide(np.nansum(residual, 0), obs.sum(0), out=np.zeros(p), where=obs.sum(0) > 0)
    u, singular, vt = np.linalg.svd(np.where(obs, residual - mu, 0), full_matrices=False)
    u = u[:, :rank] * np.sqrt(singular[:rank])
    v = vt[:rank].T * np.sqrt(singular[:rank])
    penalty = 4 / np.median(variance)
    ridge = np.eye(rank) * penalty
    target = np.where(obs, residual, 0.0)
    previous = np.inf
    for iteration in range(30):
        gram = np.einsum("ij,jk,jl->ikl", weights, v, v) + ridge
        rhs = (weights * (target - mu)) @ v
        u = np.linalg.solve(gram, rhs[..., None])[..., 0]
        gram = np.einsum("ij,ik,il->jkl", weights, u, u) + ridge
        rhs = (weights * (target - mu)).T @ u
        v = np.linalg.solve(gram, rhs[..., None])[..., 0]
        mu = np.divide((weights * (target - u @ v.T)).sum(0), weights.sum(0),
                       out=mu.copy(), where=weights.sum(0) > 0)
        error = np.where(obs, residual - (mu + u @ v.T), 0)
        loss = np.sum(error ** 2 / variance) / 2 + penalty * (np.sum(u ** 2) + np.sum(v ** 2)) / 2
        if iteration > 4 and abs(previous - loss) < 2e-6 * max(1, abs(loss)):
            break
        previous = loss

    def unpack(vector):
        return (vector[:n * rank].reshape(n, rank), vector[n * rank:-p].reshape(p, rank), vector[-p:])

    def objective(vector):
        left, right, center = unpack(vector)
        error = np.where(obs, center + left @ right.T - target, 0)
        grad = error / variance
        loss = 0.5 * np.sum(error * grad) + 0.5 * penalty * (np.sum(left ** 2) + np.sum(right ** 2))
        return loss, np.r_[(grad @ right + penalty * left).ravel(),
                           (grad.T @ left + penalty * right).ravel(), grad.sum(0)]

    initial = np.r_[u.ravel(), v.ravel(), mu]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=120, ftol=1e-8, gtol=1e-4, maxls=30))
    if np.isfinite(result.fun) and result.fun <= objective(initial)[0] + 1e-8:
        return unpack(result.x)
    return u, v, mu


class ModuleGMF:
    """在固定 QC 偏移之上联合拟合生物信号和可选的技术系数增量。"""

    def __init__(self, rank, iterations=500):
        """设置优化规模。

        Args:
            rank: 低秩因子数。
            iterations: 优化器迭代上限。
        """
        self.rank = rank
        self.iterations = iterations

    def fit(self, y, offset, basis, sigma, warm=None, technical=None, *, joint=None):
        """估计蛋白均值、低秩结构、协变量效应和受 QC 约束的 Δβ。

        Args:
            y: 运行 × 蛋白的 log2 丰度矩阵。
            offset: 初始技术偏移 T0。
            basis: 蛋白 × 协变量的正交基，无协变量时为零列。
            sigma: 各蛋白噪声标准差。
            warm: 继续迭代时使用的模型。
            joint: 新流程的联合设计、二次惩罚及线性约束。
            technical: 设计矩阵、QC 残差统计量、锚定权重和岭惩罚，省略时固定偏移。
        """
        n, p = y.shape
        k = self.rank
        obs = np.isfinite(y)
        target = np.where(obs, y - offset, 0)
        variance = sigma ** 2
        penalty = 4 / np.median(variance)
        feature_penalty = 8 / np.median(variance)
        self.basis = basis
        q = basis / np.sqrt(p)

        def project(loadings):
            # 防止低秩载荷与已知蛋白协变量重复解释同一方向。
            return loadings - q @ (q.T @ loadings)

        if warm is None:
            u, v, mu = initialize(y, offset, k, variance)
        else:
            u, v, mu = warm.U, warm.V, warm.mu
        if joint is not None:
            x, reg, rhs = joint
            eligible = np.ones(p, bool)
        elif technical is None:
            x = np.empty((n, 0))
            reg = np.empty((p, 0, 0))
            rhs = np.empty((0, p))
            eligible = np.zeros(p, bool)
        else:
            x, (gram, cross, count), anchor, ridge = technical
            reg = anchor * gram + ridge * np.eye(x.shape[1])
            rhs = anchor * cross.T
            eligible = count >= 3

        left_end = n * k
        right_end = left_end + p * k
        center_end = right_end + p
        feature_end = center_end + n * basis.shape[1]

        def unpack(vector):
            left = vector[:left_end].reshape(n, k)
            right = project(vector[left_end:right_end].reshape(p, k))
            center = vector[right_end:center_end]
            gamma = vector[center_end:feature_end].reshape(n, -1)
            # 保留 2.6.6 的参数顺序。每蛋白方差和末尾检测偏移在默认模式下固定为零。
            delta = vector[feature_end + p:-1].reshape(-1, p) * eligible
            return left, right, center, gamma, delta

        constant = 0.5 * np.sum(obs.sum(0) * np.log(variance))

        def objective(vector):
            left, right, center, gamma, delta = unpack(vector)
            # 单次测量没有自身差分，GMF 的生物信号只用于拟合，不从观测中扣除。
            mean = center + left @ right.T + gamma @ basis.T + x @ delta
            error = np.where(obs, mean - target, 0)
            grad = error / variance
            loss = 0.5 * np.sum(error * grad) + constant
            loss += 0.5 * penalty * (np.sum(left ** 2) + np.sum(right ** 2))
            loss += 0.5 * feature_penalty * np.sum(gamma ** 2)
            # QC 组内对比提供二次约束，Study 残差提供另一部分梯度。
            qc_grad = np.einsum("pij,jp->ip", reg, delta) - rhs
            loss += 0.5 * np.sum(delta * (qc_grad - rhs) / variance)
            gradient = np.r_[(grad @ right + penalty * left).ravel(),
                             project(grad.T @ left + penalty * right).ravel(), grad.sum(0),
                             (grad @ basis + feature_penalty * gamma).ravel(),
                             np.zeros(p), ((x.T @ grad + qc_grad / variance) * eligible).ravel(), 0.0]
            return loss, gradient

        initial = np.r_[u.ravel(), project(v).ravel(), mu, np.zeros(n * basis.shape[1] + p + x.shape[1] * p + 1)]
        bounds = [(None, None)] * feature_end + [(0, 0)] * p + [(None, None) if valid else (0, 0)
                                                for _ in range(x.shape[1]) for valid in eligible] + [(0, 0)]
        result = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                          options=dict(maxiter=self.iterations, ftol=1e-8, gtol=1e-4, maxls=40))
        self.U, self.V, self.mu, self.gamma, self.delta = unpack(result.x)
        self.converged = bool(result.success)
        self.message = str(result.message)
        return self

    def mean(self):
        """返回去除技术项后的生物信号预测。"""
        return self.mu + self.U @ self.V.T + self.gamma @ self.basis.T


def feature_basis(table, columns):
    """将蛋白协变量转换为正交基。

    Args:
        table: 蛋白协变量表。
        columns: 蛋白列顺序。
    """
    if not table.index.is_unique or set(table.index) != set(columns):
        raise ValueError('Feature IDs must exactly match protein/precursor columns')
    a = table.loc[columns].to_numpy(float, copy=True)
    if not np.isfinite(a).all():
        raise ValueError('Feature metadata must be complete and numeric; no implicit imputation')
    a -= a.mean(0)
    (u, s, v) = np.linalg.svd(a, full_matrices=False)
    keep = s > max(s[0] * 1e-08, 1e-10) if len(s) else np.zeros(0, bool)
    if keep.sum() > min(12, len(columns) // 5):
        raise ValueError('Too many feature directions for this research model')
    return (u[:, keep] * np.sqrt(len(columns)), v[keep].T / s[keep] * np.sqrt(len(columns)))
