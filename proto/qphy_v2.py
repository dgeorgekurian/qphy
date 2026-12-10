import numpy as np
import scipy

# _____________________________________________________________________________________________________________________________________________________________________ #

""" CHANGES 

- updated "q2p", "p2q" functions to accept pre-computed pre-FFT & post-FFT phases to speed up algorithms involving multiple function calls
- new functions "q2p_phase" and "p2q_phase" to compute pre-FFT & post-FFT phases to be used in "q2p", "p2q" above
- added support for cylindrical phase space in "coherent" function via parameter geo
- optimised "coherent" function to use sparse matrices instead of dense ones
- updated "coherent" to compute ground state of a shifted Harper Hamiltonian instead of keeping the Hamiltonian at origin and then shifting the ground state
- updated "husimi" to compute husimi only at a sampled grid using either newly implemented parameters "sample", "q_idx" or "p_idx"
- optimize kernel matrix calculation in "husimi" for sparse and non-sparse cases (replaced loops with vector manip)
- added "kickAfterFree" parameter in "kickedmap_optr" function
- new function "kickedmap_evolve"
- new function "haar" to compute haar random state
- added code in "shannon" to avoid zero input in np.log

"""


# _____________________________________________________________________________________________________________________________________________________________________ #

""" Q, P BASIS TRANSFORMATION ON TORAL PHASE SPACE """


# transform states and operators from q basis to p basis representation
def q2p(x, alpha=0, beta=0, optr=False, pre=None, post=None):
    # for vectors
    if not optr:
        # for 1D vectors
        if x.ndim == 1:
            if pre is None or post is None:
                N = len(x)  # dimension of space
                n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
                if pre is None:
                    pre = np.exp(-2j*np.pi*beta*n) if beta !=0 else 1
                if post is None:
                    post = np.exp(-2j*np.pi*alpha*(beta/N + n)) if alpha != 0 else 1
            return np.fft.fft(x * pre, norm="ortho") * post
            
        # for 2D vectors
        elif x.ndim == 2:
            if pre is None or post is None:
                N1, N2 = x.shape  # dimension of space
                n1 = np.linspace(0, 1, N1, endpoint=False)        # array with m th element = m/N
                n2 = np.linspace(0, 1, N2, endpoint=False)        # array with m th element = m/N
                if pre is None:
                    pre = np.exp(-2j*np.pi * (beta[0]*n1.reshape(-1, 1) + beta[1]*n2.reshape(1, -1))) if (beta[0] != 0 or beta[1] != 0) else 1
                if post is None:
                    post = np.exp(-2j*np.pi * (alpha[0] * (beta[0]/N1 + n1.reshape(-1, 1)) + alpha[1] * (beta[1]/N2 + n2.reshape(1, -1)))) if (alpha[0] != 0 or alpha[1] != 0) else 1
            return np.fft.fft2(x * pre, norm="ortho") * post

        else:
            raise TypeError("Argument x in q2p should either be of shape (N,) or (N1,N2) for optr=False")

    # for operators
    else:
        # for 1D operators
        if x.ndim == 2:
            N = len(x)  # dimension of space
            if x.shape[1] != N:
                raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")    #########################
            if pre is None or post is None:
                n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N
                delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
                if pre is None:
                    pre = np.exp(-2j*np.pi*beta*delta_n) if beta !=0 else 1
                if post is None:
                    post = np.exp(-2j*np.pi*alpha*delta_n) if alpha != 0 else 1
            y = np.fft.fft(x * pre, norm="ortho", axis=0)           # 1D FFT performed on each column of y
            return np.fft.ifft(y, norm="ortho", axis=1) * post          # 1D inverse FFT performed on each row of y
        
        elif x.ndim == 4:
            N1, N2, N1p, N2p = x.shape
            if N1 != N1p or N2 != N2p:
                raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")
            if pre is None or post is None:
                n1 = np.linspace(0, 1, N1, endpoint=False)
                n2 = np.linspace(0, 1, N2, endpoint=False)
                dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
                dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
                if pre is None:
                    pre = np.exp(-2j*np.pi * (beta[0] * dn1 + beta[1] * dn2)) if (beta[0] != 0 or beta[1] != 0) else 1
                if post is None:
                    post = np.exp(-2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2)) if (alpha[0] != 0 or alpha[1] != 0) else 1
            y = np.fft.fft2(x * pre, axes=(0, 1), norm="ortho")
            return np.fft.ifft2(y, axes=(2, 3), norm="ortho") * post

        else:
            raise TypeError("Argument x in q2p should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")


# transform states and operators from q basis to p basis representation
def p2q(x, alpha=0, beta=0, optr=False, pre=None, post=None):
    # for vectors
    if not optr:
        # for 1D vectors
        if x.ndim == 1:
            if pre is None or post is None:
                N = len(x)  # dimension of space
                n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
                if pre is None:
                    pre = np.exp(2j*np.pi*alpha*n) if alpha != 0 else 1
                if post is None:
                    post = np.exp(2j*np.pi*beta*(alpha/N + n)) if beta !=0 else 1
            return np.fft.ifft(x * pre, norm="ortho") * post
            
        # for 2D vectors
        elif x.ndim == 2:
            if pre is None or post is None:
                N1, N2 = x.shape  # dimension of space
                n1 = np.linspace(0, 1, N1, endpoint=False)        # array with m th element = m/N
                n2 = np.linspace(0, 1, N2, endpoint=False)        # array with m th element = m/N
                if pre is None:
                    pre = np.exp(2j*np.pi * (alpha[0]*n1.reshape(-1, 1) + alpha[1]*n2.reshape(1, -1))) if (alpha[0] != 0 or alpha[1] != 0) else 1
                if post is None:
                    post = np.exp(2j*np.pi * (beta[0] * (alpha[0]/N1 + n1.reshape(-1, 1)) + beta[1] * (alpha[1]/N2 + n2.reshape(1, -1)))) if (beta[0] != 0 or beta[1] != 0) else 1
            return np.fft.ifft2(x * pre, norm="ortho") * post

        else:
            raise TypeError("Argument x in p2q should either be of shape (N,) or (N1,N2) for optr=False")
    
    # for operators
    else:
        # for 1D operators
        if x.ndim == 2:
            N = len(x)  # dimension of space
            if x.shape[1] != N:
                raise TypeError("Argument x in p2q should either be of shape (N,) or (N1,N2,N1,N2) for optr=True")
            if pre is None or post is None:
                n = np.linspace(0, 1, N, endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
                delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
                if pre is None:
                    pre = np.exp(2j*np.pi*alpha*delta_n) if alpha != 0 else 1
                if post is None:
                    post = np.exp(2j*np.pi*beta*delta_n) if beta !=0 else 1
            y = np.fft.ifft(x * pre, norm="ortho", axis=0)          # 1D inverse FFT performed on each column of y
            return np.fft.fft(y, norm="ortho", axis=1) * post         # 1D FFT performed on each row of y
        
        # for 2D operators
        elif x.ndim == 4:
            N1, N2, N1p, N2p = x.shape
            if N1 != N1p or N2 != N2p:
                raise TypeError("Argument x in p2q should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")
            if pre is None or post is None:
                n1 = np.linspace(0, 1, N1, endpoint=False)
                n2 = np.linspace(0, 1, N2, endpoint=False)
                dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
                dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
                if pre is None:
                    pre = np.exp(2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2)) if (alpha[0] != 0 or alpha[1] != 0) else 1
                if post is None:
                    post = np.exp(2j*np.pi * (beta[0] * dn1 + beta[1] * dn2)) if (beta[0] != 0 or beta[1] != 0) else 1
            y = np.fft.ifft2(x * pre, axes=(0, 1), norm="ortho")
            return np.fft.fft2(y, axes=(2, 3), norm="ortho") * post

        else:
            raise TypeError("Argument x in p2q should either be of shape (N,N) or (N1,N2,N1,N2) for optr=True")


# pre-calculate phase factors used in q2p() for better performance
def q2p_phase(N, alpha=0, beta=0, optr=False):
# N - list of Hilbert space dimensions of subsystems
# for 1D systems N = [N1]
# for 2D (bipartite) systems N = [N1, N2]

    dim = len(N)

    # for vectors
    if not optr:
        # for 1D vectors
        if dim == 1:
            n = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
            pre = np.exp(-2j*np.pi*beta*n) if beta !=0 else 1
            post = np.exp(-2j*np.pi*alpha*(beta/N[0] + n)) if alpha != 0 else 1
            
        # for 2D vectors
        elif dim == 2:
            n1 = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N
            n2 = np.linspace(0, 1, N[1], endpoint=False)        # array with m th element = m/N
            pre = np.exp(-2j*np.pi * (beta[0]*n1.reshape(-1, 1) + beta[1]*n2.reshape(1, -1))) if (beta[0] != 0 or beta[1] != 0) else 1
            post = np.exp(-2j*np.pi * (alpha[0] * (beta[0]/N[0] + n1.reshape(-1, 1)) + alpha[1] * (beta[1]/N[1] + n2.reshape(1, -1)))) if (alpha[0] != 0 or alpha[1] != 0) else 1

        else:
            raise TypeError("q2p_phase() only supports 1 or 2 dimensions at the moment")

    # for operators
    else:
        # for 1D operators
        if dim == 1:
            n = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N
            delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
            pre = np.exp(-2j*np.pi*beta*delta_n) if beta != 0 else 1
            post = np.exp(-2j*np.pi*alpha*delta_n) if alpha != 0 else 1
        
        elif dim == 2:
            n1 = np.linspace(0, 1, N[0], endpoint=False)
            n2 = np.linspace(0, 1, N[1], endpoint=False)
            dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
            dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
            pre = np.exp(-2j*np.pi * (beta[0] * dn1 + beta[1] * dn2)) if (beta[0] != 0 or beta[1] != 0) else 1
            post = np.exp(-2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2)) if (alpha[0] != 0 or alpha[1] != 0) else 1

        else:
            raise TypeError("q2p_phase() only supports 1 or 2 dimensions at the moment")

    return pre, post


# pre-calculate phase factors used in p2q() for better performance
def p2q_phase(N, alpha=0, beta=0, optr=False):
# N - list of Hilbert space dimensions of subsystems
# for 1D systems N = [N1]
# for 2D (bipartite) systems N = [N1, N2]

    dim = len(N)

    # for vectors
    if not optr:
        # for 1D vectors
        if dim == 1:
            n = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N ----> faster than np.arange(N)/N
            pre = np.exp(2j*np.pi*alpha*n) if alpha != 0 else 1
            post = np.exp(2j*np.pi*beta*(alpha/N[0] + n)) if beta !=0 else 1
            
        # for 2D vectors
        elif dim == 2:
            n1 = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N
            n2 = np.linspace(0, 1, N[1], endpoint=False)        # array with m th element = m/N
            pre = np.exp(2j*np.pi * (alpha[0]*n1.reshape(-1, 1) + alpha[1]*n2.reshape(1, -1))) if (alpha[0] != 0 or alpha[1] != 0) else 1
            post = np.exp(2j*np.pi * (beta[0] * (alpha[0]/N[0] + n1.reshape(-1, 1)) + beta[1] * (alpha[1]/N[1] + n2.reshape(1, -1)))) if (beta[0] != 0 or beta[1] != 0) else 1

        else:
            raise TypeError("p2q_phase() only supports 1 or 2 dimensions at the moment")

    # for operators
    else:
        # for 1D operators
        if dim == 1:
            n = np.linspace(0, 1, N[0], endpoint=False)        # array with m th element = m/N
            delta_n = n.reshape(-1, 1) - n.reshape(1, -1)       # matrix with m,m' th element = (m - m')/N
            pre = np.exp(2j*np.pi*alpha*delta_n) if alpha != 0 else 1
            post = np.exp(2j*np.pi*beta*delta_n) if beta !=0 else 1
        
        elif dim == 2:
            n1 = np.linspace(0, 1, N[0], endpoint=False)
            n2 = np.linspace(0, 1, N[1], endpoint=False)
            dn1 = n1.reshape(-1, 1, 1, 1) - n1.reshape(1, 1, -1, 1)
            dn2 = n2.reshape(1, -1, 1, 1) - n2.reshape(1, 1, 1, -1)
            pre = np.exp(2j*np.pi * (alpha[0] * dn1 + alpha[1] * dn2)) if (alpha[0] != 0 or alpha[1] != 0) else 1
            post = np.exp(2j*np.pi * (beta[0] * dn1 + beta[1] * dn2)) if (beta[0] != 0 or beta[1] != 0) else 1
            
        else:
            raise TypeError("p2q_phase() only supports 1 or 2 dimensions at the moment")

    return pre, post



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
# geo - geometry of phase space 
#   0 --> torus
#   1 --> cylinder
def coherent(N, alpha=0, beta=0, qBasis=True, dn=0, dm=0, dtype=np.complex128, geo=0):

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N

    # cylindrical phase space
    if geo == 1:
        if qBasis:
            print("WARNING: harperGrnState() operates in cylindrical phase space (geo=1) only with momentum space representation (qBasis=False)")
            qBasis = False
        alpha = 0

    # use q basis representation
    if qBasis:
        phase = -beta + dm/N
        pq = (alpha - dn)/N + n                       # position eigen values q/Q
        dx = -dm

    # use p basis representation
    else:
        phase = alpha - dn/N
        pq = (beta - dm)/N + n                       # momentum eigen values p/P
        dx = dn

    main_diag = 2 - np.cos(2*np.pi*pq, dtype=dtype)
    uppr_diag = np.full(N-1, -0.5 * np.exp(2j*np.pi*dx/N))
    lowr_diag = np.full(N-1, -0.5 * np.exp(-2j*np.pi*dx/N))

    if geo == 1:    # cylindrical phase space
        diagonals = [lowr_diag, main_diag, uppr_diag]
        offsets = [-1,0,1]
    else:    # toral phase space
        cornr_ele = -0.5 * np.exp(2j*np.pi*phase)
        diagonals = [cornr_ele.conjugate(), lowr_diag, main_diag, uppr_diag, cornr_ele]
        offsets = [-N+1,-1,0,1,N-1]

    # Harper Hamiltonian centred at (dn, dm) in q or p basis as per "qBasis" input
    Hh = scipy.sparse.diags(diagonals=diagonals, offsets=offsets, shape=(N, N), dtype=np.complex128, format="csr")

    # solving eigen value problem for ground state
    Eh, psiH = scipy.sparse.linalg.eigsh(Hh, k=1, which="SA")   # compute only the smallest eigen value & its eigen vector
    Eh = Eh[0]
    psiH = psiH[:,0]

    return psiH



# _____________________________________________________________________________________________________________________________________________________________________ #


""" HUSIMI FUNCTION ON TORAL PHASE SPACE """

def husimi(psi, psiH=None, alpha=0, beta=0, qBasis=True, useSparse=True, sparseThreshold=1e-3, sample=1, q_idx=None, p_idx=None):
    """
    psi:
        State vector       : shape (N,)
        Density matrix     : shape (N,N)

    psiH:
        Single fiducial state              : shape (N,)
        Dense translated states            : shape (Ns_q,Ns_p,N)
        Sparse translated states           : shape (Ns_q*Ns_p,N)

    sample:
        Evaluate Husimi at every sample-th phase-space point (not used if q_idx & p_idx are provided)

    q_idx, p_idx:
        array of sampled phase space points to calculate Husimi
    """

    psi = np.asarray(psi, dtype=complex)

    if psi.ndim == 1:
        N = psi.shape[0]
        inputType = 'state'
    elif psi.ndim == 2 and psi.shape[0] == psi.shape[1]:
        N = psi.shape[0]
        inputType = 'density'
    else:
        raise ValueError("psi must have shape (N,) for state vectors or (N,N) for density matrices.")

    if not isinstance(sample, (int, np.integer)) or isinstance(sample, (bool, np.bool_)) or sample < 1:
        raise ValueError("sample must be a positive integer.")

    q_idx = np.arange(0, N, sample) if q_idx is None else np.asarray(q_idx, dtype=int).ravel()
    p_idx = np.arange(0, N, sample) if p_idx is None else np.asarray(p_idx, dtype=int).ravel()
    Ns_q = len(q_idx)
    Ns_p = len(p_idx)
    dtype = np.complex64

    if N > 300 and not useSparse:
        useSparse = True
        sparseThreshold = 1e-3
        print('WARNING !! Not recommended to use non-sparse matrices for N>300. Switching to useSparse=True mode')

    # Check supplied fiducial states
    findPsiHMatrix = True

    if psiH is not None:
        if isinstance(psiH, np.ndarray) and psiH.shape == (N,):
            psiH0 = np.asarray(psiH, dtype=dtype)

        elif scipy.sparse.issparse(psiH) and psiH.shape == (Ns_p*Ns_q, N):
            if useSparse:
                findPsiHMatrix = False
            else:
                psiH = psiH.toarray().reshape(Ns_p, Ns_q, N)
                findPsiHMatrix = False

        elif isinstance(psiH, np.ndarray) and psiH.shape == (Ns_p, Ns_q, N):
            if useSparse:
                psiH = scipy.sparse.csr_array(psiH.reshape(Ns_p*Ns_q, N))
            findPsiHMatrix = False

        else:
            print('WARNING !! Input psiH has an incompatible shape or datatype. Recomputing fiducial states.')
            psiH0 = coherent(N, alpha, beta, dtype=dtype, qBasis=qBasis)

    else:
        psiH0 = coherent(N, alpha, beta, dtype=dtype, qBasis=qBasis)

    # Generate translated fiducial states
    if findPsiHMatrix:
        if useSparse:
            k_idx = np.where(np.abs(psiH0) > sparseThreshold)[0]

            k = k_idx[None, None, :]
            m = p_idx[:, None, None]            # p translations  (axis 0 -> rows of Hpq)
            n = q_idx[None, :, None]            # q translations  (axis 1 -> columns of Hpq)
            psiH_val = psiH0[k_idx][None, None, :]

            if qBasis:
                shifted_idx = k + n
                col = shifted_idx % N
                qPhase = np.exp(-2j*np.pi*beta*(shifted_idx // N))
                pPhase = np.exp(2j*np.pi*(alpha + col)*m/N)
            else:
                shifted_idx = k + m
                col = shifted_idx % N
                qPhase = np.exp(-2j*np.pi*(beta + k)*n/N)
                pPhase = np.exp(2j*np.pi*alpha*(shifted_idx // N))

            data = (psiH_val * qPhase * pPhase).astype(dtype, copy=False)    # shape (Ns_p, Ns_q, K)
            rows = np.broadcast_to(np.arange(Ns_p)[:, None, None]*Ns_q + np.arange(Ns_q)[None, :, None], data.shape)
            cols = np.broadcast_to(col, data.shape)

            psiH = scipy.sparse.coo_array(
                (data.ravel(), (rows.ravel(), cols.ravel())),
                shape=(Ns_p*Ns_q, N), dtype=dtype
            ).tocsr()

        else:
            psiH = np.empty((Ns_p, Ns_q, N), dtype=dtype)

            for j, n in enumerate(q_idx):
                Tq_psiH = qtranslate(psiH0, beta, r=int(n), qBasis=qBasis)
                for i, m in enumerate(p_idx):
                    psiH[i, j] = ptranslate(Tq_psiH, alpha, r=int(m), qBasis=qBasis)

    # Calculate Husimi function
    if useSparse:
        if inputType == 'state':
            Hpq = psiH @ psi.conj()
            Hpq = (Hpq.real**2 + Hpq.imag**2).reshape(Ns_p, Ns_q)
        else:
            Hpq = psiH.conjugate() @ psi
            Hpq = np.asarray(psiH.multiply(Hpq).sum(axis=1)).real.reshape(Ns_p, Ns_q)

    else:
        if inputType == 'state':
            Hpq = np.einsum('mnj,j->mn', psiH, psi.conj(), optimize=True)
            Hpq = Hpq.real**2 + Hpq.imag**2
        else:
            Hpq = np.einsum('mni,ij,mnj->mn', psiH.conjugate(), psi, psiH, optimize=True).real

    return Hpq, psiH



# _____________________________________________________________________________________________________________________________________________________________________ #

""" FLOQUET OPERATOR ON TORAL PHASE SPACE """

def kickedmap_optr(N, V, f, K=1, T=1, alpha=0, beta=0, Q=1, P=1, qBasis=True, kickAfterFree=True):
    # V - potential energy - function of q and K alone
    # f - kinetic energy - function of p alone

    n = np.linspace(0, 1, N, endpoint=False)    # index divided by N
    q = ((alpha/N + n) % 1) * Q                 # position eigen values   
    p = ((beta/N + n) % 1) * P                  # momentum eigen values

    # matrix representation in q basis
    if qBasis:
        if kickAfterFree:
            return np.diag(np.exp(-2j*np.pi*N*T*V(q, K))) @ p2q(np.diag(np.exp(-2j*np.pi*N*T*f(p))), alpha=alpha, beta=beta, optr=True)
        else:
            return p2q(np.diag(np.exp(-2j*np.pi*N*T*f(p))), alpha=alpha, beta=beta, optr=True) @ np.diag(np.exp(-2j*np.pi*N*T*V(q, K)))
    
    # matrix representation in p basis
    else:
        if kickAfterFree:
            return q2p(np.diag(np.exp(-2j*np.pi*N*T*V(q, K))), alpha=alpha, beta=beta, optr=True) @ np.diag(np.exp(-2j*np.pi*N*T*f(p)))
        else:
            return np.diag(np.exp(-2j*np.pi*N*T*f(p))) @ q2p(np.diag(np.exp(-2j*np.pi*N*T*V(q, K))), alpha=alpha, beta=beta, optr=True)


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
    x = x[x > 1e-15]
    return - np.sum(x * np.log(x))



# _____________________________________________________________________________________________________________________________________________________________________ #

""" KICKED MAP EVOLUTION """

# evolves input state psi0 by dt time periods forward in time
# input and output states are expected to be in q1, q2 basis
def kickedmap_evolve(psi0, Uq, Up, dt=1, alpha=0, beta=0, phase=None, kickAfterFree=True):
# Uq - unitary operator for kick (in q space) (independent of p)
# Up - unitary operator for free evoln (in p space) (independent of q)
# phase - list of pre-calculated pre/post phase factors in q2p / p2q for better performance
# phase = [q2p_prephase, q2p_postphase, p2q_prephase, p2q_postphase]

    dt = int(dt)
    psi = psi0
    
    if phase is None:
        phase = [None]*4
        phase[0], phase[1] = q2p_phase(N = Uq.shape, alpha=alpha, beta=beta)
        phase[2], phase[3] = p2q_phase(N = Uq.shape, alpha=alpha, beta=beta)

    if dt > 0:      # evolve forward in time
        for t in range(dt):
            if kickAfterFree: # time evolve between instances just AFTER a kick
                psi = Uq * p2q(Up * q2p(psi, pre=phase[0], post=phase[1]), pre=phase[2], post=phase[3])
            else:             # time evolve between instances just BEFORE a kick
                psi = p2q(Up * q2p(Uq * psi, pre=phase[0], post=phase[1]), pre=phase[2], post=phase[3])

    elif dt < 0:    # evolve backward in time
        for t in range(-dt):
            if kickAfterFree: # time evolve between instances just AFTER a kick
                psi = p2q(Up.conj() * q2p(Uq.conj() * psi, pre=phase[0], post=phase[1]), pre=phase[2], post=phase[3])
            else:             # time evolve between instances just BEFORE a kick
                psi = Uq.conj() * p2q(Up.conj() * q2p(psi, pre=phase[0], post=phase[1]), pre=phase[2], post=phase[3])

    return psi



# _____________________________________________________________________________________________________________________________________________________________________ #

""" HAAR RANDOM STATE """

def haar(N, rng=None, seed=None):
    if rng is None:     # if rng (random no generator is not given, same set of "random" numbers are generated for each function call with the same seed)
        if seed is None:
            rng = np.random.default_rng(seed=42)
        else:
            rng = np.random.default_rng(seed=seed)
    z = rng.standard_normal(2*N)
    z = z/np.linalg.norm(z)
    return z[:N] + 1j*z[N:]