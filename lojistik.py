import torch


class Lojistik:
    def __init__(self, lam, adim=500):
        self.lam, self.adim = lam, adim

    def _x(self, X):
        X = (torch.as_tensor(X, device="cuda", dtype=torch.float32) - self.ort) / self.std
        return torch.cat([torch.ones(len(X), 1, device="cuda"), X], 1)

    def egit(self, X, y, K):
        X = torch.as_tensor(X, device="cuda", dtype=torch.float32)
        self.ort = X.mean(0)
        self.std = X.std(0).pow(2).mean().sqrt()
        X = self._x(X)
        y = torch.as_tensor(y, device="cuda")
        m = len(X)
        Y = torch.nn.functional.one_hot(y, K).float()
        T = torch.zeros(X.shape[1], K, device="cuda")
        ceza = torch.ones(X.shape[1], 1, device="cuda")
        ceza[0] = 0
        opt = torch.optim.LBFGS([T], max_iter=self.adim, history_size=10,
                                tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def maliyet():
            logP = torch.log_softmax(X @ T, 1)
            J = -(Y * logP).sum() / m + self.lam / (2 * m) * (ceza * T * T).sum()
            T.grad = X.T @ (logP.exp() - Y) / m + self.lam / m * ceza * T
            return J

        opt.step(maliyet)
        self.T = T
        self.J = float(maliyet())
        return self

    def olasilik(self, X):
        return torch.softmax(self._x(X) @ self.T, 1)


def olcumler(P, y):
    y = torch.as_tensor(y, device=P.device)
    Y = torch.nn.functional.one_hot(y, P.shape[1]).float()
    return {"dogruluk": 100 * float((P.argmax(1) == y).float().mean()),
            "kareler": float(((P - Y) ** 2).sum(1).mean())}
