
import matplotlib.pyplot as plt
import numpy as np


class ExtendedKalmanFilter():
    """
    Implementation of an Extended Kalman Filter.
    """
    def __init__(self, mu, sigma, g, g_jac, h, h_jac, R=0., Q=0.):
        self.mu = mu
        self.sigma = sigma
        self.g = g
        self.h = h
        self.g_jac = g_jac
        self.h_jac = h_jac
        self.R = R
        self.Q = Q

    def __call__(self, z):
        """
        Perform one step of EKF prediction and update.
        
        :param z: observation
        :return: updated state mean and covariance
        """

        mu_pred = self.g(self.mu)
        F = self.g_jac(self.mu)
        Q_matrix = np.diag([self.R, 0])
        sigma_pred = F @ self.sigma @ F.T + Q_matrix
        
        z_pred = self.h(mu_pred)
        H = self.h_jac(mu_pred)
        
        y = z - z_pred
        S = H @ sigma_pred @ H.T + self.Q 
        K = sigma_pred @ H.T / S
        
        self.mu = mu_pred + (K.flatten() * y)
        self.sigma = (np.eye(len(self.mu)) - K @ H) @ sigma_pred
        
        return self.mu, self.sigma


def plot_prediction(t, ground_truth, predict_mean, predict_cov):
    """
    Plot ground truth vs. predicted value.

    :param t: 1-dimensional array representing timesteps, in seconds.
    :param ground_truth: Tx1 array of ground truth values
    :param predict_mean: TxD array of mean vectors
    :param predict_cov: TxDxD array of covariance matrices
    """
    gt_x, gt_a = ground_truth[:, 0], ground_truth[:, 1]
    pred_x, pred_a = predict_mean[:, 0], predict_mean[:, 1]
    pred_x_std = np.sqrt(predict_cov[:, 0, 0])
    pred_a_std = np.sqrt(predict_cov[:, 1, 1])

    plt.figure(figsize=(7, 10))
    plt.subplot(211)
    plt.plot(t, gt_x, color='k')
    plt.plot(t, pred_x, color='g')
    plt.fill_between(
        t,
        pred_x-pred_x_std,
        pred_x+pred_x_std,
        color='g',
        alpha=0.5)
    plt.legend(("ground_truth", "prediction"))
    plt.xlabel("time (s)")
    plt.ylabel(r"$x$")
    plt.title(r"EKF estimation: $x$")

    plt.subplot(212)
    plt.plot(t, gt_a, color='k')
    plt.plot(t, pred_a, color='g')
    plt.fill_between(
        t,
        pred_a-pred_a_std,
        pred_a+pred_a_std,
        color='g',
        alpha=0.5)
    plt.legend(("ground_truth", "prediction"))
    plt.xlabel("time (s)")
    plt.ylabel(r"$\alpha$")
    plt.title(r"EKF estimation: $\alpha$")

    plt.show()


def problem3(T,Q,R,alpha_true,x_true,x_hat,alpha_hat,P):
    """
    Solve the EKF estimation problem using the template structure.
    """
    def g(state):
        x, alpha = state
        return np.array([alpha * x, alpha])
    
    def g_jac(state):
        x, alpha = state
        return np.array([[alpha, x], [0.0, 1.0]])
    
    def h(state):
        x, alpha = state
        return np.sqrt(x**2 + 1)
    
    def h_jac(state):
        x, alpha = state
        return np.array([[x / np.sqrt(x**2 + 1), 0.0]])
    
    mu = np.array([x_hat, alpha_hat])
    ekf = ExtendedKalmanFilter(mu, P, g, g_jac, h, h_jac, R, Q)
    
    x_true_hist = [x_true]
    x_hat_hist = [x_hat]
    alpha_hat_hist = [alpha_hat]
    ground_truth = [[x_true, alpha_true]]
    predict_mean = [[x_hat, alpha_hat]]
    predict_cov = [P.copy()]
    
    for t in range(T):
        w = np.random.normal(0, np.sqrt(R))
        x_true = alpha_true * x_true + w
        
        v = np.random.normal(0, np.sqrt(Q))
        z = np.sqrt(x_true**2 + 1) + v
        
        mu, sigma = ekf(z)
        x_hat, alpha_hat = mu
        
        x_true_hist.append(x_true)
        x_hat_hist.append(x_hat)
        alpha_hat_hist.append(alpha_hat)
        ground_truth.append([x_true, alpha_true])
        predict_mean.append([x_hat, alpha_hat])
        predict_cov.append(sigma.copy())
    
    
    t = np.arange(T + 1)
    ground_truth = np.array(ground_truth)
    predict_mean = np.array(predict_mean)
    predict_cov = np.array(predict_cov)
    
    plot_prediction(t, ground_truth, predict_mean, predict_cov)


if __name__ == '__main__':
    T = 20
    Q = 1.0    
    R = 0.5    
    alpha_true = 0.1
    x_true = 2.0
    x_hat = 1.0  
    alpha_hat = 2.0  
    P = np.array([[2.0, 0.0],[0.0, 2.0]])  
    problem3(T,Q,R,alpha_true,x_true,x_hat,alpha_hat,P)
