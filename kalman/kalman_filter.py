import matplotlib.pyplot as plt
import numpy as np


class KalmanFilter():
    """
    Implementation of a Kalman Filter.
    """
    def __init__(self, mu, Sigma, A, C,p_true, R=0., Q=0.,):
        self.mu = mu
        self.Sigma = Sigma
        self.A = A
        self.C = C
        self.Q = Q
        self.p_true = p_true
        self.R = np.eye(4)*R

    def __call__(self, t):
        mu_bar = self.A @ self.mu
        Sigma_bar = self.A @ self.Sigma @ self.A.T  + self.R
        z = self.p_true[t] + np.random.normal(0, np.sqrt(self.Q))

        S = (self.C @ Sigma_bar @ self.C.T)[0,0] + self.Q
        K = Sigma_bar @ self.C.T / S
        self.mu = mu_bar + K @ (z - self.C @ mu_bar)
        self.Sigma = (np.eye(4) - K @ self.C) @ Sigma_bar
        return self.mu[0,0]
        

def plot_prediction(t, ground_truth, measurement, predict_mean, predict_cov):
    """
    Plot ground truth vs. predicted value.

    :param t: 1-dimensional array representing timesteps, in seconds.
    :param ground_truth: Tx1 array of ground truth values
    :param measurement: Tx1 array of sensor values
    :param predict_mean: TxD array of mean vectors
    :param predict_cov: TxDxD array of covariance matrices
    """
    predict_pos_mean = predict_mean[:, 0]
    predict_pos_std = predict_cov[:, 0, 0]

    plt.figure()
    plt.plot(t, ground_truth, color='k')
    plt.plot(t, measurement, color='r')
    plt.plot(t, predict_pos_mean, color='g')
    plt.fill_between(
        t,
        predict_pos_mean-predict_pos_std,
        predict_pos_mean+predict_pos_std,
        color='g',
        alpha=0.5)
    plt.legend(("ground truth", "measurements", "predictions"))
    plt.xlabel("time (s)")
    plt.ylabel("position (m)")
    plt.title("Predicted Values")
    plt.show()


def plot_mse(t, ground_truth, predict_means, no_noise_mse=None):
    """
    Plot MSE of your KF over many trials.

    :param t: 1-dimensional array representing timesteps, in seconds.
    :param ground_truth: Tx1 array of ground truth values
    :param predict_means: NxTxD array of T mean vectors over N trials
    :param no_noise_mse: NxTxD array of T mean vectors over N trials without process noise
    """
    predict_pos_means = predict_means[:, :, 0]
    errors = ground_truth.squeeze() - predict_pos_means
    mse = np.mean(errors**2, axis=0)

    plt.figure()
    
    if no_noise_mse is not None:
        no_noise_pos_means = no_noise_mse[:, :, 0]
        no_noise_errors = ground_truth.squeeze() - no_noise_pos_means
        no_noise_mse_vals = np.mean(no_noise_errors**2, axis=0)
        plt.plot(t, no_noise_mse_vals, label='No Process Noise (R = 0)', color='blue')
        plt.plot(t, mse, label='With Process Noise (R > 0)', color='red')
        plt.legend()
        plt.title("Prediction Mean-Squared Error Comparison")
    else:
        plt.plot(t, mse)
        plt.title("Prediction Mean-Squared Error")
    
    plt.xlabel("time (s)")
    plt.ylabel("position MSE (m^2)")
    plt.show()


def problem2a(N, T, A, C, Q, mu0, Sigma0, p_true):
    print(" - First part started")
    
    all_predictions = np.zeros((N, T))
    first_trial_predictions = np.zeros(T)
    first_trial_measurements = np.zeros(T)
    first_trial_means = np.zeros((T, 4))
    first_trial_covs = np.zeros((T, 4, 4))
    
    for trial in range(N):
        kalman_filter = KalmanFilter(mu0.copy(), Sigma0.copy(), A, C, p_true, R=0, Q=Q)
        
        for t in range(T):
            p_est_k = kalman_filter(t)
            all_predictions[trial, t] = p_est_k
            
            if trial == 0:
                first_trial_predictions[t] = p_est_k
                first_trial_measurements[t] = p_true[t] + np.random.normal(0, np.sqrt(Q))
                first_trial_means[t] = kalman_filter.mu.flatten()
                first_trial_covs[t] = kalman_filter.Sigma
    
    plot_mse(np.arange(1, T+1), p_true.reshape(-1, 1), all_predictions.reshape(N, T, 1))
    plot_prediction(np.arange(T), p_true, first_trial_measurements, 
                   first_trial_means, first_trial_covs)
    
    print(" - First part is done")

    return all_predictions.reshape(N, T, 1)


def problem2b(N, T, A, C, Q, mu0, Sigma0, p_true, R, no_noise_mse=None):
    print(" - Second part started")
    
    all_predictions = np.zeros((N, T))
    
    first_trial_predictions = np.zeros(T)
    first_trial_measurements = np.zeros(T)
    first_trial_means = np.zeros((T, 4))
    first_trial_covs = np.zeros((T, 4, 4))
    
    for trial in range(N):
        kalman_filter = KalmanFilter(mu0.copy(), Sigma0.copy(), A, C, p_true, R=R, Q=Q)
        
        for t in range(T):
            p_est_k = kalman_filter(t)
            all_predictions[trial, t] = p_est_k
            
            if trial == 0:
                first_trial_predictions[t] = p_est_k
                first_trial_measurements[t] = p_true[t] + np.random.normal(0, np.sqrt(Q))
                first_trial_means[t] = kalman_filter.mu.flatten()
                first_trial_covs[t] = kalman_filter.Sigma
    
    plot_mse(np.arange(1, T+1), p_true.reshape(-1, 1), all_predictions.reshape(N, T, 1), no_noise_mse)
    print(" - Second part is done")


if __name__ == '__main__':

    T,N=100,1000
    p_true = np.sin(0.1*np.arange(T))
    A=np.array([[1,0.1,0,0],[0,1,0.1,0],[0,0,1,0.1],[0,0,0,1]])
    C = np.array([[1,0,0,0]])
    Sigma0 = np.eye(4)*10
    mu0 = np.array([[5],[1],[0],[0]])
    R = 0.1

    all_errors = problem2a(N=N,T=T,A=A,C = C,Q = 1.0,mu0 = mu0,Sigma0 = Sigma0,p_true=p_true)
    problem2b(N=N,T=T,A=A,C = C,Q = 1.0,mu0 = mu0,Sigma0 = Sigma0,p_true=p_true,R = R,no_noise_mse = all_errors)
