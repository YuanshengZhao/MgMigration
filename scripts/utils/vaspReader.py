import numpy as np

def readDOS(pth="."):
    with open(pth+"/DOSCAR","r") as fp:
        for _ in range(6): fp.readline()
        return np.loadtxt(fp).T
def getEF(pth="."):
    with open(pth+"/OUTCAR","r") as fp:
        for line in fp:
            if line.startswith(" Fermi energy:"):
                return float(line.split()[-1])
    raise RuntimeError("Fermi energy not found in OUTCAR")
def getERG(pth="."):
    erg=np.NAN
    with open(pth+"/OUTCAR","r") as fp:
        for line in fp:
            if "energy without entropy" in line:
                erg=float(line.split()[4])
    return erg

# def getERGHIST(pth="./OSZICAR"):
#     erg=[]
#     lns=0
#     with open(pth,"r") as fp:
#         for line in fp:
#             if "F=" in line:
#                 erg.append(float(lns))
#             else:
#                 lns=line.split()[2]
#     return erg

def getERGHIST(pth="./OSZICAR"):
    erg=[]
    with open(pth,"r") as fp:
        for line in fp:
            if "T=" in line:
                lns=line.split()[6]
                erg.append(float(lns))
            elif "F=" in line:
                lns=line.split()[2]
#                 print(line,line.split())
                erg.append(float(lns))
    return erg

def getMDHIST(pth="./OSZICAR"):
    erg=[]
    with open(pth,"r") as fp:
        for line in fp:
            if "T=" in line:
                lns=line.split()
                erg.append([float(lns[i]) for i in [2,4,6,10]])
    return erg

def getERGLast(pth="./OSZICAR"):
    erg=np.nan
    try:
        with open(pth,"r") as fp:
            for line in fp:
                if ("DMP:" in line) or ("CGA:" in line) or ("DAV:" in line) or ("F=" in line):
                    lns=line.split()[2]
                    erg=float(lns)
    except:pass
    return erg

