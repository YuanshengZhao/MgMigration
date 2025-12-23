# this script can:
# - get WAVECAR info
# - compute inner product

import numpy as np
import os,sys
import scipy.special as special
import scipy.interpolate as interpolate
import UnitConverter as UC
from PAWPOTCAR import PAWPOTCAR,real_sph_harm

potcar_dir="$VASPDIR/paw_PBE.54"

class WAVEREADER():
    def __init__(self,path):
        self.fp=open(path,"rb")
        # rec_len is the length of "a row"
        # row 1:
        self.rec_len,self.n_spin,self.prec=np.fromfile(self.fp,dtype=np.float64,count=3).astype(int)
        if self.prec==45200:
            self.prec=np.complex64
        else: raise NotImplementedError("precesion",self.prec)
        print("n_spin",self.n_spin)

        # row 2:
        self.fp.seek(self.rec_len)
        temp=np.fromfile(self.fp,dtype=np.float64,count=12)
        self.num_K,self.num_band,self.ecut=int(temp[0]),int(temp[1]),temp[2]
        print("num_K",self.num_K)
        print("num_band",self.num_band)
        print("ecut",self.ecut)
        self.axes=temp[3:].reshape(3,3)
        self.gaxes=np.pi*2*np.linalg.inv(self.axes).T

    def getCoef(self,i_spin,i_k,i_band_begin=0,i_band_end=0,return_ks=False):
        if i_spin>=self.n_spin: raise RuntimeError("Bad spin")
        if i_k>=self.num_K: raise RuntimeError("Bad #(k)")
        if i_band_begin>i_band_end or i_band_end>self.num_band: raise RuntimeError("Bad #(band)")
        # seek to ispin and ik
        seek_base=self.rec_len*(2+(i_spin*self.num_K+i_k)*(1+self.num_band))
        self.fp.seek(seek_base)
        temp=np.fromfile(self.fp,dtype=np.float64,count=3*self.num_band+4)
        n_pw=int(temp[0])
        this_k=np.array(temp[1:4])
        ergocc=temp[4:].reshape(self.num_band,3)[:,[0,2]]

        if return_ks:
            # compute klim
            kmaxsq=self.ecut/((UC.ReducedPlanckConstant/UC.Angstrom)**2/(2*UC.MassOfElectron)/UC.Electronvolt)*.99999
            lim=4+np.ceil((np.sqrt(kmaxsq/np.sum(np.square(self.gaxes),axis=-1)))).astype(int)
            ks=np.reshape(
                    np.meshgrid(np.concatenate((np.arange(0,1+lim[2]),np.arange(-lim[2],0))),
                                np.concatenate((np.arange(0,1+lim[1]),np.arange(-lim[1],0))),
                                np.concatenate((np.arange(0,1+lim[0]),np.arange(-lim[0],0))),
                                indexing='ij')
                ,(3,-1)).T
            ks=np.flip(ks,axis=-1)+[this_k] # in the unit of recp latt
            igv_cut=np.where(np.sum(np.square(np.matmul(ks,self.gaxes)),axis=-1)<kmaxsq)[0]
            if len(igv_cut)!=n_pw: raise RuntimeError("n_pw inconsistent: file:",n_pw,"generated",len(igv_cut))
            ks=ks[igv_cut]
        else: ks=None
        
        coef=np.zeros([i_band_end-i_band_begin,n_pw],dtype=self.prec)
        for i_band in range(i_band_begin,i_band_end):
            self.fp.seek(seek_base+(i_band+1)*self.rec_len)
            coef[i_band-i_band_begin]=np.fromfile(self.fp,dtype=self.prec,count=n_pw)
        
        return this_k,ergocc,coef,ks

    def toRealSpace(self,this_k,coef_in):
        # compute klim
        kmaxsq=self.ecut/((UC.ReducedPlanckConstant/UC.Angstrom)**2/(2*UC.MassOfElectron)/UC.Electronvolt)*.99999
        lim=4+np.ceil((np.sqrt(kmaxsq/np.sum(np.square(self.gaxes),axis=-1)))).astype(int)
        print(lim)
        ks=np.reshape(
                    np.meshgrid(np.concatenate((np.arange(0,1+lim[2]),np.arange(-lim[2]-1,0))),
                                np.concatenate((np.arange(0,1+lim[1]),np.arange(-lim[1]-1,0))),
                                np.concatenate((np.arange(0,1+lim[0]),np.arange(-lim[0]-1,0))),
                                indexing='ij')
                ,(3,-1)).T
        ks=np.flip(ks,axis=-1)+[this_k] # in the unit of recp latt
        igv_cut=np.where(np.sum(np.square(np.matmul(ks,self.gaxes)),axis=-1)<kmaxsq)[0]
        if len(igv_cut)!=len(coef_in[0]): raise RuntimeError("n_pw inconsistent: file:",n_pw,"generated",len(igv_cut))
        lim=np.flip(2*lim+2)
        coef_out=np.zeros([len(coef_in),*lim],dtype=self.prec)
        coef_temp=np.zeros(np.product(lim),dtype=self.prec)
        print("fft dimen",lim)

#         norm=coef_temp.size/np.sqrt(np.linalg.det(self.axes))
        norm=1
        for i in range(len(coef_in)):
            coef_temp[igv_cut]=coef_in[i]
            coef_out[i]=np.fft.ifftn(coef_temp.reshape(lim))*norm
        return coef_out

    def close(self):
        print("WAVECAR closed")
        self.fp.close()
    
    def __enter__(self):
        return self
    def __exit__(self, exception_type, exception_value, exception_traceback):
        self.close()

class AEDOT():
    def __init__(self,work,i_k,pots):
        self.potcar=[PAWPOTCAR(potfile=potcar_dir+"/%s/POTCAR"%(_)) for _ in pots]

        with open(work+"/POSCAR") as fp:
            fp.readline()
            scl=float(fp.readline())
            a1=np.array([float(x) for x in fp.readline().split()])*scl
            a2=np.array([float(x) for x in fp.readline().split()])*scl
            a3=np.array([float(x) for x in fp.readline().split()])*scl
            latt=np.array([a1,a2,a3])

            elm=fp.readline().split()
            self.num=[int(x) for x in fp.readline().split()]
            ll=len(elm)
            assert ll==len(self.num)==len(self.potcar)

            while fp.readline()[0].upper()!="D": pass
            self.xyz=[]
            for ii in range(ll):
                ei,ni=elm[ii],self.num[ii]
                xyz1=[]
                for _ in range(ni):
                    xyz1.append([float(x) for x in fp.readline().split()[:3]])
                self.xyz.append(xyz1)
        self.xyz=[np.array(x) for x in self.xyz]
        print("POSCAR:",elm,self.num,[pp.element for pp in self.potcar])

        with WAVEREADER(work+"/WAVECAR") as wv:
            self.ks=wv.getCoef(0,i_k,0,0,1)[-1]
            self.kg_real=np.matmul(self.ks,wv.gaxes)
            self.kg_abs=np.sqrt(np.sum(self.kg_real**2,axis=-1))
            self.kg_unt=self.kg_real.copy()
            self.kg_unt[1:]/=np.reshape(self.kg_abs[1:],[-1,1])
            self.Vol=np.abs(np.linalg.det(wv.axes))

        self.gt=[np.exp(2j*np.pi*np.matmul(xx,self.ks.T)) for xx in self.xyz]

        self.beta0p=[]
        for pp in self.potcar:
            print(pp.element,flush=True)
            beta0s=[]
            for i_proj in range(len(pp.proj_l)):
                ll=pp.proj_l[i_proj]
                glC=pp.spl_qproj[i_proj](self.kg_abs)
                print("projector",i_proj,"l =",ll,"m -> ",end="",flush=True)
                for mm in range(-ll,ll+1):
                    beta0s.append(glC*real_sph_harm(ll,mm,self.kg_unt))
                    print(mm,end=" ",flush=True)
                print("")
            self.beta0p.append(beta0s)

        self.ntot=0
        for nn,pp in zip(self.num,self.potcar):
            self.ntot+=nn*np.sum(pp.proj_l*2+1)

        self.mats=[]
        for pp in self.potcar:
            dln=np.log(np.mean(pp.rgrid[1:]/pp.rgrid[:-1]))
            tl=pp.proj_l*2+1
            mat=np.sum(tl)
            base=[0]+list(np.cumsum(tl[:-1]))
            mat=np.zeros([mat,mat])

            for i1 in range(len(pp.proj_l)):
                for i2 in range(i1+1):
                    if pp.proj_l[i1]==pp.proj_l[i2]:
                        psps=np.sum((pp.paw_ps_wfc[i1]*pp.paw_ps_wfc[i2]-pp.paw_ae_wfc[i1]*pp.paw_ae_wfc[i2])*pp.rgrid)*dln/self.Vol
                        for mm in range(tl[i1]):
                            mat[base[i1]+mm,base[i2]+mm]=mat[base[i2]+mm,base[i1]+mm]=psps
            self.mats.append(mat)

    def computeAug(self,coef):
        beta=np.zeros(self.ntot,dtype=np.complex128)
        nt=0
        for pp,bt0s,g1 in zip(self.potcar,self.beta0p,self.gt):
            # print(pp.element,end=" ",flush=True)
            for bt0 in bt0s:
                # print("#",end="",flush=True)
                bb0=bt0*coef
                for gg1 in g1:
                    beta[nt]=np.sum(bb0*gg1)
                    nt+=1
            # print("")
        return beta

    def dot(self,cf1,cf2,bt1,bt2):
        nload=0
        psum=np.sum(np.conjugate(cf2)*cf1)
        for nn,mm in zip(self.num,self.mats):
            gn=nn*mm.shape[0]
            bb1=             bt1[nload:nload+gn] .reshape(-1,nn)
            bb2=np.conjugate(bt2[nload:nload+gn]).reshape(-1,nn)
            psum-=np.einsum("ij,ik,kj",bb2,mm,bb1)
            nload+=gn
        return psum

    # compute matrix element of local operator 
    # with on site approx, i.e. augmentation part < phi_i | A | psi_j > ~= A@site < phi_i | psi_j >
    # rf1 and rf2 is real space coeficients
    def matElms(self,rf1,rf2,bt1,bt2,operator,onsite):
        nload=0
        iat=0
        psum=np.sum(np.conjugate(rf1)*operator*rf2)
        for nn,mm in zip(self.num,self.mats):
            gn=nn*mm.shape[0]
            bb1=             bt1[nload:nload+gn] .reshape(-1,nn)
            bb2=np.conjugate(bt2[nload:nload+gn]).reshape(-1,nn)
            psum-=onsite[iat]*np.einsum("ij,ik,kj",bb2,mm,bb1)
            nload+=gn
            iat+=1
        return psum
    
