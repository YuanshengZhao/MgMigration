import numpy as np
import re
from scipy.interpolate import CubicSpline as cs

def real_sph_harm(l,m,x):
    if l==0: 
        if m==0: return np.sqrt(1/(4*np.pi))+np.zeros(len(x))
        else: raise ValueError("invalid l,m = %d,%d"%(l,m))
    elif l==1:
        if m==-1: return np.sqrt(3/(4*np.pi))*x[:,1]
        elif m==0: return np.sqrt(3/(4*np.pi))*x[:,2]
        elif m==1: return np.sqrt(3/(4*np.pi))*x[:,0]   
        else: raise ValueError("invalid l,m = %d,%d"%(l,m))
    elif l==2:
        if m==-2: return np.sqrt(15/(4*np.pi))*x[:,0]*x[:,1]
        if m==-1: return np.sqrt(15/(4*np.pi))*x[:,1]*x[:,2]
        elif m==0: return np.sqrt(5/(16*np.pi))*(3*np.square(x[:,2])-1)
        elif m==1: return np.sqrt(15/(4*np.pi))*x[:,0]*x[:,2]   
        elif m==2: return np.sqrt(15/(16*np.pi))*(np.square(x[:,0])-np.square(x[:,1]))
        else: raise ValueError("invalid l,m = %d,%d"%(l,m))
    else: raise NotImplementedError("l = %d"%(l))
        
# check orthonormal...
# n=1000
# theta=np.reshape((np.arange(n)+.5)/n*np.pi,[1,-1])
# phi=np.reshape((np.arange(n)+.5)/n*2*np.pi,[-1,1])
# xs=np.transpose([np.reshape(np.sin(theta)*np.cos(phi),-1),
#                  np.reshape(np.sin(theta)*np.sin(phi),-1),
#                  np.reshape(np.cos(theta)*np.ones_like(phi),-1)])
# def ingYlm(l1,m1,l2,m2):
#     return np.sum(np.reshape(np.sin(theta)*np.ones_like(phi),-1)*
#                   real_sph_harm(l1,m1,xs)*real_sph_harm(l2,m2,xs))*\
#                   2*np.pi**2/n**2
# lms=[(0,0),(1,-1),(1,0),(1,1),(2,-2),(2,-1),(2,0),(2,1),(2,2)]
# for k1 in lms:
#     for k2 in lms:
#         print("%3d %3d | %3d %3d -> %.4f"%(*k1,*k2,np.abs(ingYlm(*k1,*k2))))

# following is copied from https://github.com/QijingZheng/VaspBandUnfolding
class PAWPOTCAR(object):
    '''
    Read projector functions and ae/ps partialwaves from VASP PBE POTCAR.
    '''

    NPSQNL = 100      # no. of data for projectors in reciprocal space
    NPSRNL = 100      # no. of data for projectors in real space

    def __init__(self, potstr=None, potfile=None):
        '''
        PAW POTCAR provides the PAW projector functions in real and reciprocal
        space. 
        '''
        if (potfile is not None) and (potstr is None):
            # read POTCAR of the first element if there are more than one in the
            # potfile
            potstr = open(potfile).read().split('End of Dataset')[0]
        assert len(potstr.strip()) != 0, "POTCAR string should not be empty!"

        non_radial_part, radial_part = potstr.split('PAW radial sets', 1)

        # read the projector functions in real/reciprocal space
        self.read_proj(non_radial_part)
        # read the ae/ps partial waves in the core region
        self.read_partial_wfc(radial_part)
        # c-spline interpolation of the projector function
        self.csplines()

    def read_proj(self, datastr):
        '''
        Read the projector functions in reciprocal space.
        '''
        dump = datastr.split('Non local Part')
        head = dump[0].strip().split('\n')
        non_local_part = dump[1:]

        # element of the potcar
        self.element = head[0].split()[1]

        # valent charges of the potcar
        self.zval = float(head[1])

        # total charge of the nuclei
        iconfiguration = head.index('   Atomic configuration') + 1
        nentries = int(head[iconfiguration].split()[0])
        self.Z = sum([float(l.split()[-1])
                 for l in head[iconfiguration+2 : iconfiguration+2+nentries]])

        # maximal G for reciprocal non local projectors
        self.proj_gmax = float(head[-1].split()[0])

        qprojs = []
        rprojs = []
        proj_l = []
        for proj in non_local_part:
            dump = proj.split('Reciprocal Space Part')
            ln_rmax_dion_part = dump[0].strip().split()
            l, nlproj = [int(xx) for xx in ln_rmax_dion_part[:2]]

            proj_l += [l] * nlproj
            self.proj_rmax = float(ln_rmax_dion_part[2])

            dion = np.asarray(ln_rmax_dion_part[3:], dtype=float)

            for rr in dump[1:]:
                reci, real = rr.split('Real Space Part')
                qprojs.append(
                    np.fromstring(reci, np.float64, sep=' ')
                )
                rprojs.append(
                    np.fromstring(real, np.float64, sep=' ')
                )

        # the real space radial grid for the projector functions
        self.proj_rgrid = np.arange(self.NPSRNL) * self.proj_rmax / self.NPSRNL
        # the reciprocal space radial grid for the projector functions
        self.proj_qgrid = np.arange(self.NPSQNL) * self.proj_gmax / self.NPSQNL
        # L quantum number for each projector functions
        self.proj_l = np.asarray(proj_l, dtype=int)
        # projector functions in reciprocal space
        self.qprojs = np.asarray(qprojs, dtype=float)
        # projector functions in real space
        self.rprojs = np.asarray(rprojs, dtype=float)

    def read_partial_wfc(self, datastr):
        '''
        Read the ps/ae partial waves.

        The data structure in POTCAR:

             grid
             aepotential
             core charge-density
             kinetic energy-density
             mkinetic energy-density pseudized
             local pseudopotential core
             pspotential valence only
             core charge-density (pseudized)
             pseudo wavefunction
             ae wavefunction
             ...
             pseudo wavefunction
             ae wavefunction
        '''
        data = datastr.strip().split('\n')
        nmax, rmax = data[0].split()[0:2]
        nmax = int(nmax)
        grid_start_idx = data.index(" grid") + 1

        core_data = np.array([
            x for line in data[grid_start_idx:]
            for x in line.strip().split()
            if not re.match(r'\ \w+', line)
        ], dtype=float)
        core_data = core_data.reshape((-1, nmax))
        # number of projectors
        nproj = self.proj_l.size

        # compensation charge radius
        self.rcomp = float(rmax)
        # core region logarithmic radial grid
        self.rgrid = core_data[0]
        # core region all-electron potential
        self.paw_aepot = core_data[1]
        # core charge-density
        self.aechg = core_data[2]
        # core charge-density pseudized
        self.pschg = core_data[7]
        # core region pseudo wavefunction
        self.paw_ps_wfc = core_data[-nproj*2::2, :]
        # core region all-electron wavefunctions
        self.paw_ae_wfc = core_data[-nproj*2+1::2, :]

    def csplines(self):
        '''
        Cubic spline interpolation of both the real and reciprocal space
        projector functions.
        '''

        # for reciprocal space projector functions, natural boundary condition
        # (Y'' = 0) is applied at both ends.
        self.spl_qproj = [
            cs(self.proj_qgrid, qproj, bc_type='natural') for qproj in
            self.qprojs
        ]
        # for real space projector functions, natural boundary condition
        # (Y'' = 0) is applied at the point N.
        self.spl_rproj = []
        for l, rproj in zip(self.proj_l, self.rprojs):
            # Copy from VASP pseudo.F ln. 444 - 448, I don't know why y1p depend on "l".
            if l == 1:
                y1p = (rproj[1] - rproj[0]) / (self.proj_rmax / self.NPSRNL)
            else:
                y1p = 0.0
            self.spl_rproj.append(
                cs(self.proj_rgrid, rproj, bc_type=((1, y1p), (2, 0)))
            )

    # def set_simpi_weight(self):
    #     '''
    #     Setup weights for simpson integration on radial grid any radial integral
    #     can then be evaluated by just summing all radial grid points with the
    #     weights SI

    #     \int dr = \sum_i w(i) * f(i)
    #     '''

    #     self.rad_simp_w = np.zeros_like(self.rgrid)
    #     # Number of points in the radial grid
    #     N = self.rgrid.size
    #     # Logarithmic grid: R(i+1) / R(i) = exp(H)
    #     # Logarithmic grid: R(i) = R(0) * exp(H*i)
    #     H = np.log((self.rgrid[-1] / self.rgrid[0])**(1. / (N-1)))

    #     for ii in range(N-1, 1, -2):
    #         self.rad_simp_w[ii] = H * self.rgrid[ii] / \
    #             3. + self.rad_simp_w[ii]
    #         self.rad_simp_w[ii-1] = H * self.rgrid[ii-1] * 4. / 3.
    #         self.rad_simp_w[ii-2] = H * self.rgrid[ii-2] / 3.

    # def radial_simp_int(self, f, inside_rcomp=False):
    #     '''
    #     Simpson integration of a function on the logarithmic radial grid.
    #     '''
    #     if not hasattr(self, "rad_simp_w"):
    #         self.set_simpi_weight()
    #     f = np.asarray(f)

    #     if inside_rcomp:
    #         idx = self.rcomp_idx
    #         return np.sum(self.rad_simp_w[0:idx] * f[0:idx])
    #     else:
    #         return np.sum(self.rad_simp_w * f)

    # def get_nablaij(self, lreal: bool=True, lforce: bool=False, kmax=200):
    #     '''
    #     Calculate the quantity

    #         nabla_{ij} = < \phi_i^{AE} | nabla_r | \phi_j^{AE} > -
    #                      < \phi_i^{PS} | nabla_r | \phi_j^{PS} >

    #     where \phi^{AE/PS} are the PAW AE/PS waves, which are real functions in
    #     VASP PAW POTCAR.

    #     Please refer to the following link for detail formulation

    #         http://qijingzheng.github.io/posts/Light-Matter-Interaction-and-Dipole-Transition-Matrix/
    #     '''
        
    #     # Calculate paw_nablaij only in these two cases:
    #     # 1. paw_nablaij not defined
    #     # 2. lforce = True, re-calculate it regardless of its existence

    #     if not hasattr(self, 'paw_nablaij') or lforce:
    #         if lreal:
    #             from pysbt import GauntTable, ylm_nabla_rlylm
    #             grad_ps_wfc = []
    #             grad_ae_wfc = []

    #             rr = self.rgrid
    #             for ii, l in enumerate(self.proj_l):
    #                 grad_ps_wfc.append(
    #                     radial_grad(rr, self.paw_ps_wfc[ii])
    #                 )
    #                 grad_ae_wfc.append(
    #                     radial_grad(rr, self.paw_ae_wfc[ii])
    #                 )

    #             self.paw_nablaij = np.zeros((3, self.lmmax, self.lmmax))
    #             for ii in range(self.lmmax):
    #                 for jj in range(self.lmmax):
    #                     n1, l1, m1 = self.ilm[ii]
    #                     n2, l2, m2 = self.ilm[jj]

    #                     A1 = np.sqrt(4*np.pi / 3) * np.array([
    #                         GauntTable(l1, l2, 1, m1, m2, m)
    #                         for m in [1, -1, 0]
    #                     ])

    #                     if (l1, m1, l2, m2) in ylm_nabla_rlylm:
    #                         A2 = np.array(ylm_nabla_rlylm[(l1, m1, l2, m2)])
    #                     else:
    #                         A2 = np.zeros(3)

    #                     if np.allclose(A1,0) and np.allclose(A2,0):
    #                         self.paw_nablaij[:,ii,jj] = 0.0
    #                         continue
                        
    #                     R1_ae = self.radial_simp_int(
    #                             self.paw_ae_wfc[n1] * grad_ae_wfc[n2]
    #                             -
    #                             (l2+1) * self.paw_ae_wfc[n1] * self.paw_ae_wfc[n2] / rr
    #                     )
    #                     R1_ps = self.radial_simp_int(
    #                             self.paw_ps_wfc[n1] * grad_ps_wfc[n2]
    #                             -
    #                             (l2+1) * self.paw_ps_wfc[n1] * self.paw_ps_wfc[n2] / rr
    #                     )

    #                     R2_ae = self.radial_simp_int(
    #                         self.paw_ae_wfc[n1] * self.paw_ae_wfc[n2] / rr
    #                     )
    #                     R2_ps = self.radial_simp_int(
    #                         self.paw_ps_wfc[n1] * self.paw_ps_wfc[n2] / rr
    #                     )

    #                     R1 = R1_ae - R1_ps
    #                     R2 = R2_ae - R2_ps

    #                     self.paw_nablaij[:,ii, jj] = R1 * A1 + R2 * A2
    #                     # self.paw_nablaij[:,jj, ii] = -self.paw_nablaij[:,ii,jj]
    #         else:
    #             from pysbt import sbt, GauntTable

    #             self.paw_nablaij = np.zeros((3, self.lmmax, self.lmmax))
    #             ss = sbt(self.rgrid, kmax=kmax)

    #             paw_ae_wfcq = []
    #             paw_ps_wfcq = []
    #             for ii, l in enumerate(self.proj_l):
    #                 R1 = self.paw_ae_wfc[ii]
    #                 R2 = self.paw_ps_wfc[ii]

    #                 G1 = ss.run(R1 / self.rgrid, l=l, norm=True)
    #                 G2 = ss.run(R2 / self.rgrid, l=l, norm=True)

    #                 paw_ae_wfcq.append(G1)
    #                 paw_ps_wfcq.append(G2)

    #             for ii in range(self.lmmax):
    #                 for jj in range(ii):
    #                     n1, l1, m1 = self.ilm[ii]
    #                     n2, l2, m2 = self.ilm[jj]
    #                     # xyz component of the angular port
    #                     nabla_ij_a  = np.sqrt(4 * np.pi / 3.) * np.array([
    #                         GauntTable(l1, l2, 1, m1, m2, m) for m in [1, -1, 0]
    #                     ]) 

    #                     if np.allclose(nabla_ij_a, 0):
    #                         continue

    #                     # radial part
    #                     nabla_ij_r = np.sum(
    #                         ss.simp_wht_kk * ss.kk**3 *
    #                         ((paw_ae_wfcq[n1] * paw_ae_wfcq[n2]) -
    #                          (paw_ps_wfcq[n1] * paw_ps_wfcq[n2]))
    #                     )

    #                     phase = (-1j)**(l2-l1-1)
    #                     self.paw_nablaij[:,ii,jj] =  phase.real * nabla_ij_r * nabla_ij_a
    #                     self.paw_nablaij[:,jj,ii] = -self.paw_nablaij[:,ii,jj]

    #     return self.paw_nablaij

    # def get_Qij(self):
    #     '''
    #     Calculate the quantity

    #         Q_{ij} = < \phi_i^{AE} | \phi_j^{AE} > - < \phi_i^{PS} | \phi_j^{PS} >

    #     where \phi^{AE/PS} are the PAW AE/PS waves, which are real functions in
    #     VASP PAW POTCAR.

    #     In POTCAR, only the radial part of the AE/PS partial waves are stored.
    #     In order to get the total AE/PS waves, a spherical harmonics should be
    #     multiplied to the radial part, i.e. 

    #         \psi^{AE/PS}(r) = (1. / r) * \phi^{AE/PS}(r) * Y(l, m)

    #     where \psi(r) is the total AE/PS partial waves, and \phi(r) are the ones
    #     stored in POTCAR. Y(l, m) is the real spherical harmonics with quantum
    #     number l and m. Note the "1 / r" in front of the equation. In practice,
    #     the r**(-2) term disappears when multiply with the integration volume
    #     "r**2 sin(theta) d theta d phi".

    #     In theory, the "Qij" should be integrated inside the PAW cut-off radius,
    #     but since the AE and PS partial waves are indentical outside the cut-off
    #     radius, therefore the terms outside the cut-off radius cancel each
    #     other. 
    #     '''

    #     if not hasattr(self, 'paw_qij'):
    #         self.paw_qij = np.zeros((self.lmmax, self.lmmax))
    #         for ii in range(self.lmmax):
    #             for jj in range(ii+1):
    #                 n1, l1, m1 = self.ilm[ii]
    #                 n2, l2, m2 = self.ilm[jj]
    #                 if (l1 == l2) and (m1 == m2):
    #                     self.paw_qij[ii,jj] = self.radial_simp_int(
    #                         self.paw_ae_wfc[n1] * self.paw_ae_wfc[n2]
    #                         -
    #                         self.paw_ps_wfc[n1] * self.paw_ps_wfc[n2]
    #                     )

    #                     self.paw_qij[jj,ii] = self.paw_qij[ii,jj]

    #     return self.paw_qij

    # @property
    # def symbol(self):
    #     '''
    #     return the symbol of the element
    #     '''
    #     return self.element

    # @property
    # def lmax(self):
    #     '''
    #     Return total number of l-channel projector functions.
    #     '''

    #     return self.proj_l.size

    # @property
    # def lmmax(self):
    #     '''
    #     Return total number of lm-channel projector functions.
    #     '''
    #     if not hasattr(self, '_lmmax'):
    #         self._lmmax = np.sum(2 * self.proj_l + 1)

    #     return self._lmmax

    # @property
    # def ilm(self):
    #     '''
    #     '''
    #     if not hasattr(self, '_ilm'):
    #         self._ilm = [
    #             (i, l, m)
    #             for i, l in enumerate(self.proj_l)
    #             for m in range(-l, l+1)
    #         ]

    #     return self._ilm

    # @property
    # def rcomp_idx(self):
    #     if not hasattr(self, '_rcomp_idx'):
    #         idx = np.searchsorted(self.rgrid, self.rcomp)
    #         self._rcomp_idx = idx

    #     return self._rcomp_idx

    # def plot(self):
    #     '''
    #     '''
    #     import matplotlib as mpl
    #     import matplotlib.pyplot as plt

    #     mpl.rcParams['axes.unicode_minus'] = False
    #     plt.style.use('ggplot')

    #     figure = plt.figure(
    #         figsize=(6.4, 6.4),
    #         # figsize = plt.figaspect(0.6),
    #         dpi=240,
    #     )

    #     axes = [
    #         plt.subplot(221),   # for real space projector functions
    #         plt.subplot(222),   # for reciprocal space projector functions
    #         plt.subplot(212)    # for ps/ae partial waves
    #     ]

    #     for ii in range(self.lmax):
    #         axes[0].plot(
    #             # self.proj_rgrid, self.rprojs[ii], label=f"L = {self.proj_l[ii]}"
    #             self.proj_rgrid, self.rprojs[ii], label="L = {}".format(
    #                 self.proj_l[ii])
    #         )
    #         axes[1].plot(
    #             # self.proj_qgrid, self.qprojs[ii], label=f"L = {self.proj_l[ii]}"
    #             self.proj_qgrid, self.qprojs[ii], label="L = {}".format(
    #                 self.proj_l[ii])
    #         )

    #         l1, = axes[2].plot(
    #             # self.rgrid, self.paw_ae_wfc[ii], label=f"L = {self.proj_l[ii]}"
    #             self.rgrid, self.paw_ae_wfc[ii], label=r"$L = {}$".format(
    #                 self.proj_l[ii])
    #         )
    #         axes[2].plot(
    #             self.rgrid, self.paw_ps_wfc[ii], ls=':',
    #             color=l1.get_color(),
    #             # label=r"$\tilde\phi_l(r)$ l = {}".format(self.proj_l[ii])
    #         )

    #     for ax in [axes[0], axes[2]]:
    #         ax.set_xlabel(r'$r\ [\AA]$', labelpad=5)

    #         ax.axhline(y=0, ls=':', color='k', alpha=0.6)
    #         ax.axvline(x=self.proj_rmax, ls=':', color='k', alpha=0.6)

    #     axes[2].legend(loc='best', fontsize='small', ncol=2)

    #     axes[1].set_xlabel(r'$G\ [\AA^{-1}]$', labelpad=5)
    #     axes[1].axhline(y=0, ls=':', color='k', alpha=0.6)
    #     axes[1].axvline(x=self.proj_gmax, ls=':', color='k', alpha=0.6)

    #     axes[0].set_title("Real-space Projectors", fontsize='small')
    #     axes[1].set_title("Reciprocal-space Projectors", fontsize='small')
    #     axes[2].set_title("AE/PS Partial Waves", fontsize='small')

    #     plt.tight_layout()
    #     plt.show()

    # def __str__(self):
    #     '''
    #     '''
    #     # pstr = f"{self.symbol:>3s}\n"
    #     # pstr += f"\n{'l':>3s}{'rmax':>12s}\n"
    #     # pstr += ''.join(
    #     #     [f"{self.proj_l[ii]:>3d}{self.proj_rmax:>12.6f}\n"
    #     #         for ii in range(self.lmax)]
    #     # )

    #     pstr = "{:>3s}\n".format(self.symbol)
    #     pstr += "\n{:>3s}{:>12s}\n".format("l", "rmax")
    #     pstr += ''.join(
    #         ["{:>3d}{:>12.6f}\n".format(self.proj_l[ii], self.proj_rmax)
    #             for ii in range(self.lmax)]
    #     )
    #     return pstr
        