import numpy as np


class DiscreteHMM:
    """
    Parameters
    ----------
    n_states : int
        Number of hidden states (Step 1: S = {S1, ..., Sn}).
    n_symbols : int
        Size of the observation vocabulary V (Step 4).
    name : str
        Label for the gesture/letter this HMM represents.
    """

    def __init__(self, n_states, n_symbols, name="HMM", seed=None):
        self.n_states = n_states
        self.n_symbols = n_symbols
        self.name = name

        rng = np.random.default_rng(seed)

        # ---- Step 2: Initial state probability distribution (pi) ----
        # ORIGINAL HMM: pi is randomly initialized then normalized.
        pi = rng.random(n_states) + 0.1
        self.pi = pi / pi.sum()

        # ---- Step 3: State transition probability matrix (A) --------
        # ORIGINAL HMM: left-to-right-ish random init, each row sums to 1.
        A = rng.random((n_states, n_states)) + 0.1
        self.A = A / A.sum(axis=1, keepdims=True)

        # ---- Step 4: Emission probability distribution (B) ----------
        # ORIGINAL HMM: discrete lookup table, each row sums to 1.
        # THIS is the exact structure that causes PROBLEM 1
        # (emission probability ambiguity) once two gestures produce
        # overlapping/near-identical quantized observation symbols.
        B = rng.random((n_states, n_symbols)) + 0.1
        self.B = B / B.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    # STEP 5a: FORWARD ALGORITHM (Likelihood Computation)
    # ------------------------------------------------------------------
    def forward(self, obs_seq):
        """
        Standard scaled Forward algorithm.

        alpha_1(j) = pi_j * b_j(o1)
        alpha_t(j) = [sum_i alpha_{t-1}(i) * a_ij] * b_j(ot)

        A scaling coefficient c_t is used ONLY to prevent numerical
        underflow (a standard textbook trick) - it does NOT change
        the algorithm's behavior or hide the modeled problems.

        Returns
        -------
        alpha : (T, N) forward probabilities (scaled)
        c     : (T,) scaling coefficients
        log_likelihood : float, log P(O|lambda)
        """
        T = len(obs_seq)
        N = self.n_states
        alpha = np.zeros((T, N))
        c = np.zeros(T)

        # alpha_1(j) = pi_j * b_j(o1)
        alpha[0] = self.pi * self.B[:, obs_seq[0]]
        c[0] = alpha[0].sum()
        if c[0] == 0:
            # PROBLEM 2 evidence: an unseen / zero-probability observation
            # was encountered because training data never produced this
            # symbol for any state. The standard algorithm has NO smoothing
            # to recover from this - likelihood collapses to zero.
            c[0] = 1e-12
        alpha[0] /= c[0]

        # alpha_t(j) = sum_i alpha_{t-1}(i) a_ij * b_j(ot)
        for t in range(1, T):
            for j in range(N):
                alpha[t, j] = np.sum(alpha[t - 1] * self.A[:, j]) * self.B[j, obs_seq[t]]
            c[t] = alpha[t].sum()
            if c[t] == 0:
                c[t] = 1e-12
            alpha[t] /= c[t]

        log_likelihood = np.sum(np.log(c))
        return alpha, c, log_likelihood

    # ------------------------------------------------------------------
    # STEP 5b: BACKWARD ALGORITHM (needed for Baum-Welch)
    # ------------------------------------------------------------------
    def backward(self, obs_seq, c):
        T = len(obs_seq)
        N = self.n_states
        beta = np.zeros((T, N))
        beta[T - 1] = 1.0 / c[T - 1]

        for t in range(T - 2, -1, -1):
            for i in range(N):
                beta[t, i] = np.sum(self.A[i] * self.B[:, obs_seq[t + 1]] * beta[t + 1])
            beta[t] /= c[t]
        return beta

    # ------------------------------------------------------------------
    # STEP 5c: BAUM-WELCH TRAINING (Parameter Re-estimation)
    # ------------------------------------------------------------------
    def baum_welch(self, obs_sequences, n_iter=30, tol=1e-4, verbose=True, log=None):
        """
        Standard Baum-Welch (EM) training over MULTIPLE observation
        sequences belonging to the SAME gesture/letter.

        IMPORTANT (PROBLEM 2 evidence):
        This is the *unmodified* re-estimation formula:

            a_ij_hat = sum_t xi_t(i,j)   / sum_t sum_k xi_t(i,k)
            b_j(vk)_hat = sum_{t: ot=vk} gamma_t(j) / sum_t gamma_t(j)

        There is NO epsilon / Laplace smoothing term added, unlike the
        thesis's proposed enhancement. If a symbol vk is never observed
        while the model is in state j during training (very likely when
        training samples are FEW or IMBALANCED), b_j(vk) is re-estimated
        to exactly 0. That zero then poisons the Forward/Viterbi
        computation the next time that symbol appears - this is the
        parameter estimation instability the thesis is documenting.

        Parameters
        ----------
        obs_sequences : list[list[int]]
            Multiple quantized observation sequences (one per training
            sample) for this single gesture/letter.
        log : list, optional
            If provided, per-iteration log-likelihood values are appended,
            useful for plotting training instability.
        """
        N, M = self.n_states, self.n_symbols
        prev_ll = None

        for it in range(n_iter):
            A_num = np.zeros((N, N))
            A_den = np.zeros(N)
            B_num = np.zeros((N, M))
            B_den = np.zeros(N)
            pi_acc = np.zeros(N)
            total_ll = 0.0

            for obs_seq in obs_sequences:
                if len(obs_seq) < 2:
                    continue
                alpha, c, ll = self.forward(obs_seq)
                beta = self.backward(obs_seq, c)
                T = len(obs_seq)
                total_ll += ll

                # gamma_t(j) = alpha_t(j) * beta_t(j)   (already scaled)
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

                pi_acc += gamma[0]

                # xi_t(i,j)
                xi_sum = np.zeros((N, N))
                for t in range(T - 1):
                    denom = np.sum(
                        alpha[t][:, None] * self.A * self.B[:, obs_seq[t + 1]][None, :]
                        * beta[t + 1][None, :]
                    )
                    if denom == 0:
                        denom = 1e-300
                    xi_t = (
                        alpha[t][:, None] * self.A * self.B[:, obs_seq[t + 1]][None, :]
                        * beta[t + 1][None, :]
                    ) / denom
                    xi_sum += xi_t

                A_num += xi_sum
                A_den += gamma[:-1].sum(axis=0)

                for k in range(M):
                    mask = np.array([1.0 if o == k else 0.0 for o in obs_seq])
                    B_num[:, k] += np.sum(gamma * mask[:, None], axis=0)
                B_den += gamma.sum(axis=0)

            n_seq = max(1, len(obs_sequences))
            # ---- Re-estimate pi (NO smoothing - standard formula) ----
            self.pi = pi_acc / n_seq
            self.pi = self.pi / (self.pi.sum() + 1e-300)

            # ---- Re-estimate A (NO smoothing - standard formula) -----
            with np.errstate(invalid="ignore", divide="ignore"):
                new_A = np.divide(A_num, A_den[:, None],
                                   out=np.zeros_like(A_num), where=A_den[:, None] != 0)
            row_sums = new_A.sum(axis=1, keepdims=True)
            # if a state was never visited, row_sums = 0 -> undefined transition
            new_A = np.divide(new_A, row_sums, out=self.A.copy(), where=row_sums != 0)
            self.A = new_A

            # ---- Re-estimate B (NO smoothing - standard formula) -----
            with np.errstate(invalid="ignore", divide="ignore"):
                new_B = np.divide(B_num, B_den[:, None],
                                   out=np.zeros_like(B_num), where=B_den[:, None] != 0)
            row_sums_b = new_B.sum(axis=1, keepdims=True)
            new_B = np.divide(new_B, row_sums_b, out=self.B.copy(), where=row_sums_b != 0)
            self.B = new_B

            if log is not None:
                log.append(total_ll)

            if verbose:
                print(f"[{self.name}] Baum-Welch iter {it+1}/{n_iter}  "
                      f"log-likelihood = {total_ll:.4f}  "
                      f"zero_emission_cells={int(np.sum(self.B == 0))}")

            if prev_ll is not None and abs(total_ll - prev_ll) < tol:
                break
            prev_ll = total_ll

        return self

    # ------------------------------------------------------------------
    # STEP 6: VITERBI ALGORITHM (Hidden State Decoding)
    # ------------------------------------------------------------------
    def viterbi(self, obs_seq):
        """
        Standard Viterbi decoding.

        v_1(j) = pi_j * b_j(o1)
        v_t(j) = max_i [ v_{t-1}(i) * a_ij ] * b_j(ot)

        NOTE (PROBLEM 3 evidence): every observation frame is given
        EQUAL weight regardless of how fast/slow it was produced.
        There is no temporal frame-weighting term here (unlike the
        thesis's proposed Adaptive Viterbi). Fast or slow signing
        speed is therefore not compensated for, which is exactly what
        we want to demonstrate as a limitation.

        Returns
        -------
        best_path : list[int]   decoded hidden-state sequence
        best_prob : float       log-probability of the best path
        """
        T = len(obs_seq)
        N = self.n_states
        # work in log-space only to avoid underflow; this does not
        # change the decoding decisions made by the standard algorithm.
        logA = np.log(self.A + 1e-300)
        logB = np.log(self.B + 1e-300)
        logPi = np.log(self.pi + 1e-300)

        delta = np.zeros((T, N))
        psi = np.zeros((T, N), dtype=int)

        delta[0] = logPi + logB[:, obs_seq[0]]

        for t in range(1, T):
            for j in range(N):
                scores = delta[t - 1] + logA[:, j]
                psi[t, j] = np.argmax(scores)
                delta[t, j] = np.max(scores) + logB[j, obs_seq[t]]

        best_path = np.zeros(T, dtype=int)
        best_path[T - 1] = np.argmax(delta[T - 1])
        best_prob = np.max(delta[T - 1])

        for t in range(T - 2, -1, -1):
            best_path[t] = psi[t + 1, best_path[t + 1]]

        return best_path.tolist(), best_prob

    # ------------------------------------------------------------------
    def to_dict(self):
        return {
            "n_states": self.n_states,
            "n_symbols": self.n_symbols,
            "name": self.name,
            "pi": self.pi,
            "A": self.A,
            "B": self.B,
        }

    @staticmethod
    def from_dict(d):
        hmm = DiscreteHMM(d["n_states"], d["n_symbols"], name=d["name"])
        hmm.pi = d["pi"]
        hmm.A = d["A"]
        hmm.B = d["B"]
        return hmm
