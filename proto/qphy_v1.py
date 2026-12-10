import numpy as np
import scipy

# _____________________________________________________________________________________________________________________________________________________________________ #

""" CHANGES 

- updated q2p, p2q functions to handle bi-partite systems as well
- deleted direct matrix multiplication based q2p_slow and p2q_slow

"""

# _____________________________________________________________________________________________________________________________________________________________________ #

""" Q, P BASIS TRANSFORMATION ON TORAL PHASE SPACE """


# transform states and operators from q basis to p basis representation
def q2p(x, alpha=0, beta=0, optr=False):
    x = np.array(x)

    # for vectors
    if not optr:
        # for 1D vectors
        if x.ndim == 1:
            N = len(x)  # dimension of space
            n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
            return np.fft.fft(x * np.exp(-2j*np.pi*beta*n), norm="ortho") * np.exp(-2j*np.pi*alpha*(beta/N + n))
            
        # for 2D vectors
        elif x.ndim == 2:
            N1, N2 = x.shape  # dimension of space
            n1 = np.linspace(0, 1, N1, endpoint=False)        # array with m th element = m/N
            n2 = np.linspace(0, 1, N2, endpoint=False)        # array with m th element = m/N
            pre_phase = np.exp(-2j*np.pi * (beta[0]*n1.reshape(-1, 1) + beta[1]*n2.reshape(1, -1)))
            post_phase = np.exp(-2j*np.pi * (alpha[0] * (beta[0]/N1 + n1.reshape(-1, 1)) + alpha[1] * (beta[1]/N2 + n2.reshape(1, -1))))
            return np.fft.fft2(x * pre_phase, norm="ortho") * post_phase

        else:
            raise TypeError("Argument x in q2p should either be of shape (N,) or (N1,N2) for optr=False")

    # for operators
    else:
        # for 1D operators
        if x.ndim == 2:
            N = len(x)  # dimension of space
            n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N
            if x.shape[1] != N:
                raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")    #########################
            delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
            y = x * np.exp(-2j*np.pi*beta*delta_n)
            y = np.fft.fft(y, norm="ortho", axis=0)           # 1D FFT performed on each column of y
            y = np.fft.ifft(y, norm="ortho", axis=1)          # 1D inverse FFT performed on each row of y
            return y * np.exp(-2j*np.pi*alpha*delta_n)
        
        elif x.ndim == 4:
            N1, N2, N1p, N2p = x.shape
            if N1 != N1p or N2 != N2p:
                raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")
            n1 = np.linspace(0, 1, N1, endpoint=False)
            n2 = np.linspace(0, 1, N2, endpoint=False)
            dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
            dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
            pre_phase = np.exp(-2j*np.pi * (beta[0] * dn1 + beta[1] * dn2))
            post_phase = np.exp(-2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2))
            y = np.fft.fft2(x * pre_phase, axes=(0, 1), norm="ortho")
            return np.fft.ifft2(y, axes=(2, 3), norm="ortho") * post_phase

        else:
            raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")


# transform states and operators from q basis to p basis representation
def p2q(x, alpha=0, beta=0, optr=False):
    x = np.array(x, dtype=complex)

    # for vectors
    if not optr:
        # for 1D vectors
        if x.ndim == 1:
            N = len(x)  # dimension of space
            n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
            return np.fft.ifft(x * np.exp(2j*np.pi*alpha*n), norm="ortho") * np.exp(2j*np.pi*beta*(alpha/N + n))
            
        # for 2D vectors
        elif x.ndim == 2:
            N1, N2 = x.shape  # dimension of space
            n1 = np.linspace(0, 1, N1, endpoint=False)        # array with m th element = m/N
            n2 = np.linspace(0, 1, N2, endpoint=False)        # array with m th element = m/N
            pre_phase = np.exp(2j*np.pi * (alpha[0]*n1.reshape(-1, 1) + alpha[1]*n2.reshape(1, -1)))
            post_phase = np.exp(2j*np.pi * (beta[0] * (alpha[0]/N1 + n1.reshape(-1, 1)) + beta[1] * (alpha[1]/N2 + n2.reshape(1, -1))))
            return np.fft.ifft2(x * pre_phase, norm="ortho") * post_phase


        else:
            raise TypeError("Argument x in p2q should either be of shape (N,) or (N1,N2) for optr=False")
    
    # for operators
    else:
        # for 1D operators
        if x.ndim == 2:
            N = len(x)  # dimension of space
            n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
            if x.shape[1] != N:
                raise TypeError("Argument x in p2q should either be of shape (N,) or (N1,N2,N1,N2) for optr=True")

            delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
            y = x * np.exp(2j*np.pi*alpha*delta_n)
            y = np.fft.ifft(y, norm="ortho", axis=0)          # 1D inverse FFT performed on each column of y
            y = np.fft.fft(y, norm="ortho", axis=1)          # 1D FFT performed on each row of y
            return y * np.exp(2j*np.pi*beta*delta_n)
        
        # for 2D operators
        elif x.ndim == 4:
            N1, N2, N1p, N2p = x.shape
            if N1 != N1p or N2 != N2p:
                raise TypeError("Argument x in p2q should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")
            n1 = np.linspace(0, 1, N1, endpoint=False)
            n2 = np.linspace(0, 1, N2, endpoint=False)
            dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
            dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
            pre_phase = np.exp(2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2))
            post_phase = np.exp(2j*np.pi * (beta[0] * dn1 + beta[1] * dn2))
            y = np.fft.ifft2(x * pre_phase, axes=(0, 1), norm="ortho")
            return np.fft.fft2(y, axes=(2, 3), norm="ortho") * post_phase

        else:
            raise TypeError("Argument x in p2q should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")



# _____________________________________________________________________________________________________________________________________________________________________ #

""" Q, P TRANSLATION MATRICES ON TORAL PHASE SPACE"""


# spatial translation matrix Tq^r
def tq_matrix(N, beta=0, r=1, qBasis=True, dtype=np.complex128):

    # matrix representation in q basis
    if qBasis:
        phase = np.full(N, np.exp(-2j * np.pi * beta * (r//N), dtype=dtype), dtype=dtype)         # dim 1 array with all elements as respective phase shifts
        phase[N-(r%N):] = np.exp(-2j * np.pi * beta * (r//N + 1), dtype=dtype)       # additional phase shift for indices that "rolled over" N
        return np.roll(np.diag(phase), r, axis=0)

    # matrix representation in p basis
    else:
        n = np.linspace(0, 1, N, endpoint=False)
        phase = np.exp(-2j * np.pi * (beta/N + n) * r, dtype=dtype)
        return np.diag(phase)


# momentum translation matrix Tp^r
def tp_matrix(N, alpha=0, r=1, qBasis=True, dtype=np.complex128):

    # matrix representation in q basis
    if qBasis:
        n = np.linspace(0, 1, N, endpoint=False)
        phase = np.exp(2j * np.pi * (alpha/N + n) * r, dtype=dtype)
        return np.diag(phase)
    
    # matrix representation in p basis
    else:
        phase = np.full(N, np.exp(2j * np.pi * alpha * (r//N), dtype=dtype), dtype=dtype)         # dim 1 array with all elements as respective phase shifts
        phase[N-(r%N):] = np.exp(2j * np.pi * alpha * (r//N + 1), dtype=dtype)       # additional phase shift for indices that "rolled over" N
        return np.roll(np.diag(phase), r, axis=0)



# _____________________________________________________________________________________________________________________________________________________________________ #

""" Q, P TRANSLATION FUNCTIONS ON TORAL PHASE SPACE"""


# spatial translate state vector by r units
def qtranslate(x, beta=0, r=1, qBasis=True, dtype=np.complex128):
    N = len(x)
    
    if qBasis:          # x is in q basis
        phase = np.full(N, np.exp(-2j * np.pi * beta * (r//N), dtype=dtype), dtype=dtype)         # dim 1 array with all elements as respective phase shifts
        phase[:r%N] = np.exp(-2j * np.pi * beta * (r//N + 1), dtype=dtype)       # additional phase shift for indices that "rolled over" N
        
        if x.ndim == 1:         # for state vectors ---> expects x to be array of shape (N,)
            return np.roll(x, r) * phase
        elif x.ndim == 2:       # for operators ---> expects x to be array of shape (N,N)
            return (np.roll(x, r, axis=(0,1)) * phase.reshape(-1,1)) * phase.reshape(1,-1).conj()
        else:
            raise TypeError("Argument x in qtranslate should either be of shape (N,) or (N,N)")

    else:               # x is in p basis
        n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
        if x.ndim == 1:         # for state vectors ---> expects x to be array of shape (N,)
            return x * np.exp(-2j * np.pi * (beta/N + n) * r, dtype=dtype)
        elif x.ndim == 2:       # for operators ---> expects x to be array of shape (N,N)
            delta_n = n.reshape(1,-1) - n.reshape(-1,1)
            return np.exp(2j * np.pi * delta_n * r, dtype=dtype) * x
        else:
            raise TypeError("Argument x in qtranslate should either be of shape (N,) or (N,N)")


# boost translate state vector by r units
def ptranslate(x, alpha=0, r=1, qBasis=True, dtype=np.complex128):
    N = len(x)

    if qBasis:          # x is in q basis
        n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
        if x.ndim == 1:         # for state vectors ---> expects x to be array of shape (N,)
            return x * np.exp(2j * np.pi * (alpha/N + n) * r, dtype=dtype)
        elif x.ndim == 2:       # for operators ---> expects x to be array of shape (N,N)
            delta_n = n.reshape(-1,1) - n.reshape(1,-1)
            return np.exp(2j * np.pi * delta_n * r, dtype=dtype) * x
        else:
            raise TypeError("Argument x in ptranslate should either be of shape (N,) or (N,N)")

    else:               # x is in p basis
        phase = np.full(N, np.exp(2j * np.pi * alpha * (r//N), dtype=dtype), dtype=dtype)         # dim 1 array with all elements as respective phase shifts
        phase[:r%N] = np.exp(2j * np.pi * alpha * (r//N + 1), dtype=dtype)       # additional phase shift for indices that "rolled over" N
        
        if x.ndim == 1:         # for state vectors ---> expects x to be array of shape (N,)
            return np.roll(x, r) * phase
        elif x.ndim == 2:       # for operators ---> expects x to be array of shape (N,N)
            return (np.roll(x, r, axis=(0,1)) * phase.reshape(-1,1)) * phase.reshape(1,-1).conj()
        else:
            raise TypeError("Argument x in ptranslate should either be of shape (N,) or (N,N)")



# _____________________________________________________________________________________________________________________________________________________________________ #

""" FIDUCIAL STATE ON TORAL PHASE SPACE """


# returns fiducial state (ground state of Harper Hamiltonian on torus) 
# shifted in q, p space dn, dm times respectively (shifts q first, then p)
def coherent(N, alpha=0, beta=0, qBasis=True, dn=0, dm=0, dtype=np.complex128):

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N

    # use q basis representation
    if qBasis:
        Tpq = tq_matrix(N, beta, qBasis=True, dtype=dtype)         # spatial translation operator in q basis
        pq = (alpha/N + n) % 1                       # position eigen values q/Q --> normalized to [0,1)

    # use p basis representation
    else:
        Tpq = tp_matrix(N, alpha, qBasis=False, dtype=dtype)      # momentum translation operator in p basis
        pq = (beta/N + n) % 1                       # momentum eigen values p/P --> normalized to [0,1)

    # Harper Hamiltonian in q or p basis as per "qBasis" input
    Hh = np.diag(2 - np.cos(2*np.pi*pq, dtype=dtype)) - 0.5 * (Tpq + Tpq.T.conj())   ## POSSIBILITY FOR OPTIMIZATION??? --- USE SPARSE MATRIX FOR Hh
    
    # solving eigen value problem for ground state
    Eh, psiH = scipy.linalg.eigh(Hh, subset_by_index=[0,0])   # subset...=[0,0] --> compute only the smallest eigen value & its eigen vector
    Eh = Eh[0]
    psiH = psiH[:,0]

    if dn != 0:
        psiH = qtranslate(psiH, beta, r=dn, qBasis=qBasis, dtype=dtype)      # shift in q space
    if dm != 0:
        psiH = ptranslate(psiH, alpha, r=dm, qBasis=qBasis, dtype=dtype)     # shift in p space

    return psiH



# _____________________________________________________________________________________________________________________________________________________________________ #

""" HUSIMI FUNCTION ON TORAL PHASE SPACE """


def husimi(psi, psiH=None, alpha=0, beta=0, qBasis=True, useSparse=True, sparseThreshold = 1e-5):
# psi - system state - shape (N,)
# psiH - fiducial state --- should be in either of the following types
#         - (N,) shaped numpy array                 --> single fiducial state centred at q=0, p=0
#         - (N,N,N) shaped numpy array              --> 2D array of fiducial states centred at each point (q,p)
#         - (N^2, N) shaped scipy.sparse matrix     --> flattened sparse version of "2D array of fiducial states centred at each point (q,p)"

 
    psi = np.array(psi, dtype=complex)
    N = len(psi)        # Hilbert space dimension
    findPsiHMatrix = True      # trigger to compute array of fiducial states
    dtype = np.complex64

    if N > 300 and not useSparse:     # safety condition to prevent crash
        useSparse = True
        sparseThreshold = 1e-3
        print('WARNING !! Not recommended to use non-sparse matrices for N>300. Switching back to useSparse=True mode')
    elif N < 50 and useSparse:
        useSparse = False
        print('WARNING !! Not recommended to use non-sparse matrices for N<50. Switching to useSparse=False mode')

    if psiH is None:        # fiducial state is not provided
        psiH0 = coherent(N, alpha, beta, dtype=dtype)   # using lower precision, default is complex128

    elif psiH.shape == (N,): # only fiducial state centred at q=0,p=0 is provided
        psiH0 = np.array(psiH, dtype=dtype)

    elif psiH.shape == (N**2, N) and useSparse and scipy.sparse.issparse(psiH):
        findPsiHMatrix = False

    elif psiH.shape == (N, N, N) and not useSparse and isinstance(psiH, np.ndarray):
        findPsiHMatrix = False

    elif psiH.shape == (N**2, N) and scipy.sparse.issparse(psiH) and not useSparse:
        print('WARNING !! Input psiH is not an N x N x N numpy array, even though useSparse is deselected. Re-computing psiH')
        # @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ OPTIMIZE - NEED NOT RECOMPUTE - ONLY CONVERT @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        psiH0 = coherent(N, alpha, beta, dtype=dtype)   # using lower precision, default is complex128

    elif psiH.shape == (N, N, N) and isinstance(psiH, np.ndarray) and useSparse:
        print('WARNING !! Input psiH is not a scipy sparse matrix, even though useSparse is selected. Re-computing psiH')
        # @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ OPTIMIZE - NEED NOT RECOMPUTE - ONLY CONVERT @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        psiH0 = coherent(N, alpha, beta, dtype=dtype)   # using lower precision, default is complex128

    else:
        print('WARNING !! Input psiH is not in accepted datatype or shape. Recomputing psiH')
        psiH0 = coherent(N, alpha, beta, dtype=dtype)   # using lower precision, default is complex128


    if useSparse:
        if findPsiHMatrix:
            row_list, col_list, data_list = [], [], []  # the sparse coordinates and data points
            for n in range(N):              #@@@@@@@@@@@@@@@@@@@@@@@@@@@@ OPTIMIZATON POSSIBLE --- VECTORIZE THIS @@@@@@@@@@@@@@@@@@@@@@@@@@@@
                Tq_psiH = qtranslate(psiH0, beta, r=n, qBasis=qBasis)
                for m in range(N):
                    TpTq_psiH = ptranslate(Tq_psiH, alpha, r=m, qBasis=qBasis)
                    nonzero_indices = np.where(np.abs(TpTq_psiH) > sparseThreshold)[0]
                    if len(nonzero_indices) > 0:
                        row_index_2d = m * N + n
                        row_list.extend([row_index_2d] * len(nonzero_indices))
                        col_list.extend(nonzero_indices)
                        data_list.extend(TpTq_psiH[nonzero_indices])

            row_list = np.array(row_list, dtype=np.uint32)
            col_list = np.array(col_list, dtype=np.uint16)
            data_list = np.array(data_list, dtype=dtype)
            psiH = scipy.sparse.coo_array((data_list, (row_list, col_list)), 
                                        shape=(N**2, N), 
                                        dtype=dtype).tocsr()  # Convert to CSR format for fast multi-threading operations
        Hpq = (np.abs(psiH.conj() @ psi)**2).reshape(N,N)   # Husimi function

    else:
        #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ NOT IMPLEMENTED FULLY - THIS IS TEMPORARY @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        Hpq = np.empty((N,N))   # Husimi function
        for n in range(N):              # OPTIMIZATON POSSIBLE --- VECTORIZE THIS
            Tq_psiH = qtranslate(psiH0, beta, r=n, qBasis=qBasis)
            for m in range(N):
                TpTq_psiH = ptranslate(Tq_psiH, alpha, r=m, qBasis=qBasis)
                Hpq[m,n] = np.abs(np.vdot(TpTq_psiH, psi))**2      # inner product
    
    return Hpq, psiH



# _____________________________________________________________________________________________________________________________________________________________________ #

""" FLOQUET OPERATOR ON TORAL PHASE SPACE """

def kickedmap_optr(N, V, f, K=1, T=1, alpha=0, beta=0, Q=1, P=1, qBasis=True):
    # V - potential energy - function of q and K alone
    # f - kinetic energy - function of p alone

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
    q = ((alpha/N + n) % 1) * Q                 # position eigen values   
    p = ((beta/N + n) % 1) * P                  # momentum eigen values

    # matrix representation in q basis
    if qBasis:
        return np.diag(np.exp(-2j*np.pi*N*T*V(q, K))) @ p2q(np.diag(np.exp(-2j*np.pi*N*T*f(p))), alpha=alpha, beta=beta, optr=True)
    
    # matrix representation in p basis
    else:
        return q2p(np.diag(np.exp(-2j*np.pi*N*T*V(q, K))), alpha=alpha, beta=beta, optr=True) @ np.diag(np.exp(-2j*np.pi*N*T*f(p)))



# _____________________________________________________________________________________________________________________________________________________________________ #

""" NEUMANN ENTROPY """

def neumann(rho):
    rho = (rho + rho.conj().T) / 2
    eigval = scipy.linalg.eigvalsh(rho)
    eigval = np.clip(eigval, 0, 1)
    eigval = eigval[eigval > 1e-15]
    return -np.sum(eigval * np.log(eigval))



# _____________________________________________________________________________________________________________________________________________________________________ #

""" SHANNON ENTROPY """

def shannon(x):
    return - np.sum(x * np.log(x))