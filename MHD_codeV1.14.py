import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

# This code solves the 2.5D (resistive) MHD equations using the semi-implicit
# method of Harned & Schnack (1986): a gravitationally stratified, isothermal
# corona with a line-tied potential arcade whose footpoints are sheared by a
# photospheric flow vz(x). Only x >= 0 is computed; x = 0 is a symmetry boundary.
# Code Version: Python 3.X
# Author:       Tyler E. Bagwell (2020)
#
# V1.14: the per-grid-point Python loops of V1.13 are replaced by NumPy array
# operations (same finite differences, same order of operations) and several bugs
# are fixed. See MHD_Code_SUMMARY.txt.


# INPUT and NORMALIZED VALUES : -------------------------
runNAME     = "V1.14"           # prefix of the recorded state files and diagnostic plots

restartLOG  = False             # True: continue from restartFILE; False: start from the initial equilibrium
restartFILE = "V1.12_n71401"    # a state file written by record() (used only if restartLOG)

    # Step counter, simulated time and shear at the start of the run (0 for a fresh start).
    # A restart reads them from restartFILE + ".json" when that file exists (record() writes
    # one since V1.14); otherwise the values set here are used.
nstep       = 0
timeSIM     = 0.                # simulated time
shearMAX    = 0.                # simulated shear
nstep_end   = 85001             # the run stops once nstep reaches nstep_end

recEVERY    = 300               # record the state at steps 1, 1+recEVERY, 1+2*recEVERY, ... and at the last step
printEVERY  = 50                # print a status line every printEVERY steps
wallMAX     = 0.                # stop after this many hours of wall-clock time, keeping the final state (0: no limit)
plotLOG     = False             # also save a diagnostic plot with every record
showINITPLOTS = False           # show the grid and initial-state plots at startup (the run waits until closed)

semiLOG     = False             # semi-implicit operator (Harned & Schnack 1986). It only pays off with a time
                                # step beyond the explicit limit (cfl > ~1); at cfl = 0.5 it changes little and
                                # makes a step ~8x slower. V1.13 ran with it off (always zero, by a bug).
visc1LOG    = True
visc2LOG    = True              # extra smoothing near the bottom (viscCOEF2, below)
gravLOG     = True
rhoDIFF     = 0.                # mass diffusion coefficient D: d(rho)/dt += D*lap(rho - rho_initial) (0: none). It
                                # smooths density spikes the grid cannot hold, e.g. at the centre of a resolved current
                                # sheet (non-physical; D ~ eta, e.g. 1e-4). Explicit, in substeps if needed.
rhoFLOOR    = 0.                # density floor, as a fraction of the initial density at the same point (0: none).
                                # The resistive current sheet is thinner than the grid, and the density in it can
                                # otherwise go negative (non-conservative: mass is added where the floor acts).
cornerLOG   = True              # the top-right corner copies its inner diagonal neighbour (False: extrapolated
                                # along both open boundaries, as in V1.13, which can drive the thin gas there negative)
rhoBOTLOG   = True              # bottom density as in Choe & Lee (1996, ApJ 472, 360, sec. 3.1): held at its
                                # initial value, with mass flowing between it and the first row above, so the
                                # base is a density reservoir. False: as in V1.13, the base drains as the arcade
                                # expands (to ~0.03 by shear 10), and the run fails at the start of reconnection.
resiLOG     = False             # resistivity at full strength (resiCOEF) from the first step, or else...
tRESI       = 1080.             # ...switched on at timeSIM = tRESI (np.inf: never) and...
tRESIRAMP   = 100.              # ...raised linearly from 0 to resiCOEF over tRESIRAMP (0: at once)

viscCOEF1   = 1./150.           # coef of (kinematic) viscosity everywhere (2e-3, i.e. 2x Choe & Lee, is
                                # unstable here: grid-scale vz oscillations grow; see MHD_Code_SUMMARY.txt)
viscCOEF2   = 1./20.            # coef of viscosity for specific smoothing near the bottom boundary
visc2SCALE  = 0.7               # height scale of the viscCOEF2 smoothing profile s2COEF
resiCOEF    = 1.0e-4            # coef of resistivity (Choe & Lee 1996 use 1e-5)

vzMAX       = 1.0e-2            # max z-direction shear speed ratioed to normalized v
tACC        = 50.               # time required for shear to accelerate to max speed vzMAX
tDECRAMP    = tRESIRAMP         # time for the shear to slow down linearly to zero (= the resistivity ramp)...
tDEC        = tRESI - tDECRAMP  # ...starting at tDEC: here the shear stops just as the resistivity switches on
                                # (tDEC = tRESI instead: it slows down while the resistivity turns on)

cfl         = 0.500
alpha       = 0.52              # predictor time-centering coef (must satisfy 0.5<alpha<1.0)
cmaxEVERY   = 1                 # recompute the max characteristic speeds (and refactor the semi-implicit
                                # matrices) every cmaxEVERY steps

tempINIT    = 1.000e+0          # temperature (currently assumes system is isothermic)
adbtCONS    = 1.000e+0          # adiabatic constant
gasR        = 1.624e-3          # gas constant
sunR        = 2.320e+1          # solar radius
surfGRAV    = 8.027e-4          # surface gravity
cLIGHT      = 93.75             # normalized speed of light: the run stops if an MHD speed exceeds it


# GRID --------
unifrmLOG = False               # Uniform grid: TRUE or FALSE
xmin, xmax = 0., 65.            # extent of the grid (xmin must be 0: symmetry boundary)
ymin, ymax = 0., 110.
mxpUNI, mypUNI = 121, 159       # number of points of a uniform grid

    # Non-uniform grid: the spacing grows from d_MIN at the origin to d_MAX as a tanh of the grid
    # index, centred on index i_CENTER and spread over about SPREAD points. The grid has as many
    # points as it takes to reach xmax, ymax with cells no larger than d_MAX (the largest spacing
    # is then lowered slightly so that the last point lands exactly on xmax, ymax). A larger
    # domain thus adds coarse cells at the outer edges and leaves the inner grid as it is.
dxMIN, dxMAX = 1./20., 15.80/20.
dyMIN, dyMAX = 1./11., 12.0/11.
xSPREAD, ySPREAD = 20., 26.
xCENTER, yCENTER = 60, 79
    # Refinement at the symmetry axis, for the resistive current sheet there: the x spacing starts at
    # dxAXIS on the axis and grows by the factor rAXIS per cell until it meets the profile above, which
    # it then follows. dxAXIS >= dxMIN: no refinement. (The Sweet-Parker sheet is ~0.015 wide for
    # eta = 1e-4: dxAXIS = 0.004 puts about 4 cells across it.)
dxAXIS      = dxMIN
rAXIS       = 1.05

def tanh_spacing(n, dmin, dmax, spread, center):
    # Grid spacings d_0 .. d_(n-1): from dmin to dmax as a tanh of the index, centred on center.
    t = np.tanh((np.arange(n) - center)/spread)
    return dmin*0.5*(1. - t) + dmax*0.5*(1. + t)

def grid_points(dmin, dmax, spread, center, extent):
    # The fewest grid points whose spacing reaches extent (the last point is at sum(d_0 .. d_(n-2))).
    n = center + 2
    while np.sum(tanh_spacing(n, dmin, dmax, spread, center)[:-1]) < extent*(1. - 1e-12):
        n += 1
    return n

def axis_refined_spacing(extent):
    # x spacings with the axis refinement: dxAXIS*rAXIS^k from the axis, until that reaches the spacing
    # of the unrefined profile at the same position, then that spacing. The cells beyond the refined
    # zone are then shrunk by a common factor (just below 1) so that the last point lands on extent;
    # one more spacing beyond it is appended (for plotting): the number of points is the result's length.
    nb = grid_points(dxMIN, dxMAX, xSPREAD, xCENTER, extent)
    db = tanh_spacing(nb, dxMIN, dxMAX, xSPREAD, xCENTER)
    xb = np.concatenate(([0.], np.cumsum(db[:-1])))             # unrefined grid points
    d, x, nfine = [], 0., None
    while x < extent*(1. - 1e-12):
        dgeo, dbase = dxAXIS*rAXIS**len(d), np.interp(x, xb, db)
        if (nfine is None and dgeo >= dbase):
            nfine = len(d)                                      # first cell of the unrefined zone
        d.append(dgeo if nfine is None else dbase)
        x += d[-1]
    d = np.array(d)
    d[nfine:] *= (extent - d[:nfine].sum())/d[nfine:].sum()
    return np.append(d, d[-1])

if (unifrmLOG==True):
    mxp, myp = mxpUNI, mypUNI
else:
    if (dxAXIS < dxMIN):
        dxAXISSPACING = axis_refined_spacing(xmax - xmin)
        mxp = len(dxAXISSPACING)                                      # number of points in x
    else:
        mxp = grid_points(dxMIN, dxMAX, xSPREAD, xCENTER, xmax - xmin)  # number of points in x
    myp = grid_points(dyMIN, dyMAX, ySPREAD, yCENTER, ymax - ymin)      # number of points in y

dx_min, dy_min = 0., 0.         # set by set_grid()
dx_max, dy_max = 0., 0.         # set by set_grid()


# INITIALIZE --------
I   = slice(1, mxp-1)           # inner x-indices
J   = slice(1, myp-1)           # inner y-indices
iR  = mxp-1                     # right-side boundary x-index
jT  = myp-1                     # top boundary y-index
iTOP = slice(0, mxp-1)          # x-indices of the top boundary (its right corner belongs to the right side)
jRS  = slice(1, myp)            # y-indices of the right-side boundary (top corner included)

dx  = np.zeros((mxp),   dtype=np.double, order='C')
xx  = np.zeros((mxp),   dtype=np.double, order='C')
xxx = np.zeros((mxp+1), dtype=np.double, order='C')     # for plotting ONLY

dy  = np.zeros((myp),   dtype=np.double, order='C')
yy  = np.zeros((myp),   dtype=np.double, order='C')
yyy = np.zeros((myp+1), dtype=np.double, order='C')     # for plotting ONLY

    # Derivative coefficients: ( index, derv. degree, three coefs (a,b,c))
dxcCOEF = np.zeros((mxp,2,3), dtype=np.double, order='C')
dxpCOEF = np.zeros((mxp,2,3), dtype=np.double, order='C')
dxmCOEF = np.zeros((mxp,2,3), dtype=np.double, order='C')

dycCOEF = np.zeros((myp,2,3), dtype=np.double, order='C')
dypCOEF = np.zeros((myp,2,3), dtype=np.double, order='C')
dymCOEF = np.zeros((myp,2,3), dtype=np.double, order='C')

    # The MHD variables are labeled 0 through 6 and stored in x:
    #   0:rho; 1:vx; 2:vy; 3:vz; 4:psi; 5:Bz; 6:pressure
    #   cur: current density vec(J)
x   = np.zeros((mxp,myp,7), dtype=np.double, order='C')
cur = np.zeros((mxp,myp,3), dtype=np.double, order='C')

bx  = np.zeros((mxp,myp), dtype=np.double)
by  = np.zeros((mxp,myp), dtype=np.double)

rhoINIT = np.zeros((mxp,myp), dtype=np.double)
psiINIT = np.zeros((mxp,myp), dtype=np.double)
preINIT = np.zeros((mxp,myp), dtype=np.double)
bINIT   = np.zeros((mxp,myp,3), dtype=np.double)

s2COEF  = np.zeros((mxp,myp), dtype=np.double)          # Smoothing strength profile for viscCOEF2

cSPEEDS = np.zeros(4)           # max characteristic speeds cx, cy, cz, cs of the semi-implicit operator
cSTEP   = None                  # step at which cSPEEDS was last computed
luCACHE = {}                    # LU factorizations of the corrector matrices, reused while unchanged


### ------------- MAIN FUNCTION ------------- ###
def main():
    global nstep, timeSIM, shearMAX

    set_grid()
    set_coef()
    initial()

    velMAX, _, _ = calc_velMAX(cfl)
    dt = cfl*min(dx_min,dy_min)/velMAX

    print("Grid: %i x %i, x in [%.4f, %.4f], y in [%.4f, %.4f]; spacing x %.4f-%.4f, y %.4f-%.4f"
          %(mxp, myp, xx[0], xx[-1], yy[0], yy[-1], dx_min, dx_max, dy_min, dy_max))
    print("dx_min: {a}, dy_min: {b}, dt: {c}" .format(a=dx_min,b=dy_min,c=dt))
    print("semi-implicit: %s | visc1: %s | visc2: %s | gravity: %s" %(semiLOG, visc1LOG, visc2LOG, gravLOG))
    if (resiLOG==True):
        print("resistivity: eta = %g from the first step" %resiCOEF)
    else:
        print("resistivity: eta = 0 until t = %g, then rising linearly to %g at t = %g"
              %(tRESI, resiCOEF, tRESI + tRESIRAMP))
    print("Steps %i -> %i from sim time %.5f, shear %.5f%s\n" %(nstep, nstep_end, timeSIM, shearMAX,
          ", or until %g h of wall-clock time" %wallMAX if wallMAX > 0 else ""))
    for name, coef in (("resistivity", resiCOEF), ("mass diffusion", rhoDIFF)):
        if (diffusion_substeps(coef, dt) > 1):
            print("%s: %i explicit substeps per step (coef*dt/dx_min^2 = %.2f)" %(name, diffusion_substeps(coef, dt), coef*dt/dx_min**2))

    if (restartLOG==False):
        record(dt)          # initial state (a restart's state is already on disk)

    # A restart appends to the diagnostics of the run it continues instead of erasing them.
    mode = 'a' if restartLOG else 'w'
    with open("jzfile.txt", mode) as jzFILE, \
         open("shearfile.txt", mode) as shearFILE, \
         open("shear_rec.txt", mode) as shearREC:

        lastREC = nstep
        tWALL, nWALL = time.time(), 0
        tSTART = time.time()

        # Main Loop -------------------
        while (nstep < nstep_end):

            stepon(dt, alpha, timeSIM, cfl)
            velMAX, iMAX, jMAX = calc_velMAX(cfl)

            nstep       += 1
            timeSIM     += dt
            shearMAX    += shear_factor(timeSIM)*vzMAX*dt
            nWALL       += 1

            ### Diagnostics ###
            jzFILE.write("%s\n" %np.abs(np.min(cur[:,:,2])))
            shearFILE.write("%s\n" %shearMAX)

            if (nstep%printEVERY==0):
                print("step %i | t %.5f | shear %.5f | eta %.2e | cA_max %.5f at (%i,%i) | c %.4f,%.4f,%.4f,%.4f | %.4f s/step"
                      %(nstep, timeSIM, shearMAX, resi_eta(timeSIM), velMAX, iMAX, jMAX, *cSPEEDS, (time.time()-tWALL)/nWALL))
                tWALL, nWALL = time.time(), 0

            if ((nstep-1)%recEVERY==0):
                print("Sim time: %.5f; Sim shear: %.5f" %(timeSIM,shearMAX))
                record(dt)
                lastREC = nstep
                shearREC.write("%i; %s\n" %(nstep,shearMAX))
                for f in (jzFILE, shearFILE, shearREC):
                    f.flush()
                if (plotLOG==True):
                    diagnostic_plotter(cfl)

            if (wallMAX > 0 and time.time() - tSTART > 3600.*wallMAX):
                print("Wall-clock limit of %g h reached at step %i, sim time %.5f: stopping." %(wallMAX, nstep, timeSIM))
                break

        # End Main Loop ---------------

        if (lastREC != nstep):
            record(dt)      # always keep the final state, to restart from
            shearREC.write("%i; %s\n" %(nstep,shearMAX))


### ---------------------------------------- ###

#
def set_grid():
    global dx_min, dy_min, dx_max, dy_max
    if unifrmLOG==True:
        dxi = float((xmax-xmin)/float(mxp-1))
        dyi = float((ymax-ymin)/float(myp-1))

        dx_min, dy_min = dxi, dyi
        dx_max, dy_max = dxi, dyi

        dx[:], xx[:]  = dxi, xmin + np.arange(mxp)*dxi
        dy[:], yy[:]  = dyi, ymin + np.arange(myp)*dyi
        xxx[:] = xmin + np.arange(mxp+1)*dxi
        yyy[:] = ymin + np.arange(myp+1)*dyi

    else:
        dx_min, dy_min = dxMIN, dyMIN

        # The last grid point, x_min + sum(d_0 .. d_(n-2)), is linear in d_MAX: solve for the d_MAX
        # (<= dxMAX, dyMAX) that puts it at xmax, ymax.
        def spacing(n, dmin, spread, center, extent):
            a = np.sum(tanh_spacing(n, 1., 0., spread, center)[:-1])     # sum of the d_MIN weights
            b = np.sum(tanh_spacing(n, 0., 1., spread, center)[:-1])     # sum of the d_MAX weights
            dmax = (extent - dmin*a)/b
            return tanh_spacing(n, dmin, dmax, spread, center), dmax

        if (dxAXIS < dxMIN):
            dx[:] = dxAXISSPACING
            dx_min, dx_max = dxAXIS, dxAXISSPACING.max()
        else:
            dx[:], dx_max = spacing(mxp, dxMIN, xSPREAD, xCENTER, xmax - xmin)
        dy[:], dy_max = spacing(myp, dyMIN, ySPREAD, yCENTER, ymax - ymin)

        # x_i = xmin + sum(dx[0:i]); xxx has one more point than xx (for pcolormesh).
        xxx[:] = xmin + np.concatenate(([0.], np.cumsum(dx)))
        yyy[:] = ymin + np.concatenate(([0.], np.cumsum(dy)))
        xx[:]  = xxx[:-1]
        yy[:]  = yyy[:-1]

    if (xx[0] != 0.):
        raise ValueError('The symmetry boundary at i=0 requires xmin = 0.')

    with open("xxREC","wb") as xxfile:
        np.save(xxfile,xx)
    with open("yyREC","wb") as yyfile:
        np.save(yyfile,yy)


#
def set_coef():
    # Three-point differencing is utilized which gives 2nd-order accuracy in a
    # uniform gridding.
    ### ------ CENTERED DIFFERENCING ------ ###
    ### ----- a:x_i+1, b:x_i, c:x_i-1 ----- ###

    for i in range(0,mxp-1):
        if (i==0):
            dx1 = xx[i] + xx[i+1]       # mirror point x_-1 = -x_1 (symmetry boundary)
            dx2 = xx[i+1] - xx[i]
        else:
            dx1 = xx[i] - xx[i-1]
            dx2 = xx[i+1] - xx[i]

        denom = dx1*dx2*(dx1+dx2)

        # coefs 1st derivatives in x:
        dxcCOEF[i,0,0] = +dx1**2/denom
        dxcCOEF[i,0,1] = +(dx2**2 - dx1**2)/denom
        dxcCOEF[i,0,2] = -dx2**2/denom
        # coefs 2nd derivatives in x:
        dxcCOEF[i,1,0] = +2.0*dx1/denom
        dxcCOEF[i,1,1] = -2.0*(dx1 + dx2)/denom
        dxcCOEF[i,1,2] = +2.0*dx2/denom

    for j in range(1,myp-1):
        dy1 = yy[j] - yy[j-1]
        dy2 = yy[j+1] - yy[j]

        denom = dy1*dy2*(dy1+dy2)

        # coefs 1st derivatives in y:
        dycCOEF[j,0,0] = +dy1**2/denom
        dycCOEF[j,0,1] = +(dy2**2 - dy1**2)/denom
        dycCOEF[j,0,2] = -dy2**2/denom
        # coefs 2nd derivatives in y:
        dycCOEF[j,1,0] = +2.0*dy1/denom
        dycCOEF[j,1,1] = -2.0*(dy1 + dy2)/denom
        dycCOEF[j,1,2] = +2.0*dy2/denom

    ### --- FORWARD-BIASED DIFFERENCING --- ###
    ### ----- a:x_i+2, b:x_i+1, c:x_i ----- ###
    for i in range(0,mxp-2):
        dx1 = xx[i+1] - xx[i]
        dx2 = xx[i+2] - xx[i+1]

        denom = dx1*dx2*(dx1+dx2)

        # coefs 1st derivatives in x:
        dxpCOEF[i,0,0] = -dx1**2/denom
        dxpCOEF[i,0,1] = +(dx1+dx2)**2/denom
        dxpCOEF[i,0,2] = -(dx2**2 + 2.0*dx1*dx2)/denom
        # coefs 2nd derivatives in x:
        dxpCOEF[i,1,0] = +2.0*dx1/denom
        dxpCOEF[i,1,1] = -2.0*(dx1 + dx2)/denom
        dxpCOEF[i,1,2] = +2.0*dx2/denom

    for j in range(0,myp-2):
        dy1 = yy[j+1] - yy[j]
        dy2 = yy[j+2] - yy[j+1]

        denom = dy1*dy2*(dy1+dy2)

        # coefs 1st derivatives in y:
        dypCOEF[j,0,0] = -dy1**2/denom
        dypCOEF[j,0,1] = +(dy1+dy2)**2/denom
        dypCOEF[j,0,2] = -(dy2**2 + 2.0*dy1*dy2)/denom
        # coefs 2nd derivatives in y:
        dypCOEF[j,1,0] = +2.0*dy1/denom
        dypCOEF[j,1,1] = -2.0*(dy1 + dy2)/denom
        dypCOEF[j,1,2] = +2.0*dy2/denom

    ### --- BACKWARD-BIASED DIFFERENCING --- ###
    ### ----- a:x_i, b:x_i-1, c:x_i-2 ------ ###
    for i in range(2,mxp):
        dx1 = xx[i-1] - xx[i-2]
        dx2 = xx[i] - xx[i-1]

        denom = dx1*dx2*(dx1+dx2)

        # coefs 1st derivatives in x:
        dxmCOEF[i,0,0] = +(dx1**2 + 2.0*dx1*dx2)/denom
        dxmCOEF[i,0,1] = -(dx1+dx2)**2/denom
        dxmCOEF[i,0,2] = +dx2**2/denom
        # coefs 2nd derivatives in x:
        dxmCOEF[i,1,0] = +2.0*dx1/denom
        dxmCOEF[i,1,1] = -2.0*(dx1+dx2)/denom
        dxmCOEF[i,1,2] = +2.0*dx2/denom

    for j in range(2,myp):
        dy1 = yy[j-1] - yy[j-2]
        dy2 = yy[j] - yy[j-1]

        denom = dy1*dy2*(dy1+dy2)

        # coefs 1st derivatives in y:
        dymCOEF[j,0,0] = +(dy1**2 + 2.0*dy1*dy2)/denom
        dymCOEF[j,0,1] = -(dy1+dy2)**2/denom
        dymCOEF[j,0,2] = +dy2**2/denom
        # coefs 2nd derivatives in y:
        dymCOEF[j,1,0] = +2.0*dy1/denom
        dymCOEF[j,1,1] = -2.0*(dy1+dy2)/denom
        dymCOEF[j,1,2] = +2.0*dy2/denom

    ### ------- SMOOTHING PROFILE 2 ------- ###
    ### ----------------------------------- ###
    s2COEF[:,:] = 1.0 - 1.0*np.tanh(yy/visc2SCALE)[None,:]
#    s2COEF[:,:] = 1.0 - 1.0*np.tanh(np.sqrt(xx[:,None]**2 + yy[None,:]**2)/1.0)


### --------------- DERIVATIVES --------------- ###
# Three-point differences on the non-uniform grid. Each dfd** function takes the
# derivative order (1 or 2), the grid index the derivative is taken at, and the three
# stencil values. The index may be an int or a slice: with a slice the stencil values
# are arrays over those indices, so a whole row, column or block is differenced at once.
#   dfdxc, dfdyc: centered          (f_i+1, f_i,   f_i-1)
#   dfdxp, dfdyp: forward-biased    (f_i+2, f_i+1, f_i  )
#   dfdxm, dfdym: backward-biased   (f_i,   f_i-1, f_i-2)
def _stencil(table, order, index, f1, f2, f3, xdir):
    if (order not in (1,2)):
        raise ValueError('Derivative order error: should be 1 or 2.')
    c = table[index, order-1]
    a, b, cc = c[...,0], c[...,1], c[...,2]
    if (xdir and np.ndim(a)==1 and max(np.ndim(f1),np.ndim(f2),np.ndim(f3))==2):
        a, b, cc = a[:,None], b[:,None], cc[:,None]     # x-coefs vary along axis 0: spread them over y
    return (a*f1 + b*f2 + cc*f3)

def dfdxc(order,index,fp1,f0,fm1): return _stencil(dxcCOEF,order,index,fp1,f0,fm1,True)
def dfdxp(order,index,fp2,fp1,f0): return _stencil(dxpCOEF,order,index,fp2,fp1,f0,True)
def dfdxm(order,index,f0,fm1,fm2): return _stencil(dxmCOEF,order,index,f0,fm1,fm2,True)
def dfdyc(order,index,fp1,f0,fm1): return _stencil(dycCOEF,order,index,fp1,f0,fm1,False)
def dfdyp(order,index,fp2,fp1,f0): return _stencil(dypCOEF,order,index,fp2,fp1,f0,False)
def dfdym(order,index,f0,fm1,fm2): return _stencil(dymCOEF,order,index,f0,fm1,fm2,False)

def DxI(f, order=1):
    # Centered x-derivative at the inner x-points of f[i,...]  (f: (mxp,) or (mxp,n)).
    return dfdxc(order, I, f[2:], f[1:-1], f[:-2])

def DyJ(f, order=1):
    # Centered y-derivative at the inner y-points of f[...,j]  (f: (myp,) or (n,myp)).
    return dfdyc(order, J, f[...,2:], f[...,1:-1], f[...,:-2])

def Dx(f, order=1):
    # Centered x-derivative of the 2D field f at all inner points [1:-1,1:-1].
    return DxI(f[:,J], order)

def Dy(f, order=1):
    # Centered y-derivative of the 2D field f at all inner points [1:-1,1:-1].
    return DyJ(f[I,:], order)

def Dx_out(f, order=1):
    # x-derivative of f[i,...] at i=1..mxp-1: centered, and backward-biased at the right side.
    return np.concatenate((DxI(f,order), np.asarray(dfdxm(order,iR,f[iR],f[iR-1],f[iR-2]))[None]), axis=0)

def Dy_all(f, order=1):
    # y-derivative of f[...,j] at all j: forward-biased at the bottom, centered, backward-biased at the top.
    return np.concatenate((np.asarray(dfdyp(order,0,f[...,2],f[...,1],f[...,0]))[...,None],
                           DyJ(f,order),
                           np.asarray(dfdym(order,jT,f[...,jT],f[...,jT-1],f[...,jT-2]))[...,None]), axis=-1)


#
def initial():
    # Set the initial system. Currently, the initial MHD system will begin in a
    # typical hydrostatic equilibrium with an embedded, potential magnetic field.
    # The ...INIT arrays are needed for restarts too: the code evolves deviations from them.

    hydrostatCOEF = surfGRAV*sunR/gasR/tempINIT
    rhoBASE = 1.000e+0

    X, Y = np.meshgrid(xx, yy, indexing='ij')

    rhoINIT[:,:] = rhoBASE*np.exp(-hydrostatCOEF*Y/(sunR + Y))

    fieldDEN = X**2 + Y**2 + 2.0*Y*np.sqrt(3) + 3.0

    psiINIT[:,:]  = (8.0/np.sqrt(3.0))*(Y + np.sqrt(3.0))/fieldDEN

    bINIT[:,:,0]  = (8.0/np.sqrt(3.0))*(-X**2 + Y**2 + 2.0*Y*np.sqrt(3.0) + 3.0)/fieldDEN**2
    bINIT[:,:,1]  = (-16.0/np.sqrt(3.0))*((Y+np.sqrt(3.0))*X)/fieldDEN**2
    bINIT[:,:,2]  = 0.0      # bz

    preINIT[:,:]  = rhoINIT * gasR * tempINIT

    # Load initial values into x variable array.
    if (restartLOG==False):
        x[:,:,0]    = rhoINIT
        x[:,:,1:4]  = 0.0           # vx, vy, vz
        x[:,:,4]    = psiINIT
        x[:,:,5]    = bINIT[:,:,2]
        x[:,:,6]    = preINIT
        bx[:,:]     = bINIT[:,:,0]
        by[:,:]     = bINIT[:,:,1]
        cur[:,:,:]  = 0.0
    else:
        load_record(restartFILE)

    if (showINITPLOTS==True):
        init_plots()

    print("Let's start! \n")


#
def load_record(filename):
    # Loads a state written by record() (V1.12 and later all use the same layout).
    global nstep, timeSIM, shearMAX

    with open(filename,"rb") as xFILE_IN:
        xHELP = np.load(xFILE_IN)
    if (xHELP.shape != (mxp,myp,12)):
        raise ValueError("%s holds a state of shape %s, but this grid needs (%i, %i, 12)."
                         %(filename, xHELP.shape, mxp, myp))

    x[:,:,:]    = xHELP[:,:,0:7]
    bx[:,:]     = xHELP[:,:,7]
    by[:,:]     = xHELP[:,:,8]
    cur[:,:,:]  = xHELP[:,:,9:12]

    metaFILE = filename + ".json"
    if os.path.exists(metaFILE):
        with open(metaFILE) as f:
            meta = json.load(f)
        if ("xmax" in meta and (abs(meta["xmax"] - xx[-1]) > 1e-9*xx[-1] or abs(meta["ymax"] - yy[-1]) > 1e-9*yy[-1])):
            raise ValueError("%s was recorded on a grid with x up to %g, y up to %g; this grid goes to %g, %g."
                             %(filename, meta["xmax"], meta["ymax"], xx[-1], yy[-1]))
        nstep, timeSIM, shearMAX = int(meta["nstep"]), float(meta["timeSIM"]), float(meta["shearMAX"])
        print("Restart from %s: step, time and shear read from %s." %(filename, metaFILE))
    else:
        print("Restart from %s: no %s, so using the nstep, timeSIM, shearMAX set in this file." %(filename, metaFILE))


#
def shear_factor(t):
    # Photospheric shear speed at time t, in units of vzMAX: a linear ramp up over tACC,
    # constant, then a linear ramp down over tDECRAMP starting at tDEC, then zero.
    if (t < tACC):
        return t/tACC
    elif (t >= tDEC and t < (tDEC+tDECRAMP)):
        return 1. - ((t-tDEC)/tDECRAMP)
    elif (t >= (tDEC+tDECRAMP)):
        return 0.0
    else:
        return 1.0


#
def crash_plot(cfl):
    # Saves a diagnostic plot of the failing state, without hiding the error if plotting fails too.
    try:
        diagnostic_plotter(cfl)
    except Exception as err:
        print("diagnostic_plotter failed: %s" %err)


#
def calc_velMAX(cfl):
    # Calculates the current maximum Alfven speed over entire computational domain
    # and where it occurs. Stops the run if the state is no longer physical.

    bad = ~np.isfinite(x).all(axis=2) | ~(x[:,:,0] > 0.)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        crash_plot(cfl)
        raise FloatingPointError("Non-finite value or non-positive density at grid point (%i,%i) "
                                 "(x=%.4f, y=%.4f): step %i, sim time %.5f, shear %.5f."
                                 %(i, j, xx[i], yy[j], nstep, timeSIM, shearMAX))

    cA = np.sqrt(bx**2 + by**2)/np.sqrt(x[:,:,0])
    cA_xIND, cA_yIND = np.unravel_index(np.argmax(cA), cA.shape)
    cA_MAX = cA[cA_xIND, cA_yIND]

    if (cA_MAX > cLIGHT):
        crash_plot(cfl)
        print("Sim time: %.5f; Sim shear: %.5f" %(timeSIM,shearMAX))
        raise ValueError('A characteristic MHD speed exceeds speed of light.')

    return cA_MAX, cA_xIND, cA_yIND


#
def stepon(dt, alpha, t, cfl):
    # The governing equations are solved by means of a semi-implicit method, which is a
    # predictor-corrector type scheme (see [Harned $ Schnack (1986)]). The current the
    # predictor-corrector iterates only once giving first-order accuracy in time.

    # xOLD holds the current time step variable values at t_n.
    # xPRDCT holds the first-order prediction values of the variables advanced time
    # step.
    # x will now hold the updated values at t_(n+1)
    global cSTEP

    xOLD        = x.copy()
    xPRDCT      = np.zeros((mxp,myp,7), dtype=np.double)
    bxPRDCT     = np.zeros((mxp,myp),   dtype=np.double)
    byPRDCT     = np.zeros((mxp,myp),   dtype=np.double)
    curPRDCT    = np.zeros((mxp,myp,3), dtype=np.double)
    velHALF     = np.zeros((mxp,myp,3), dtype=np.double)    # the half-step velocity

    # (1): Predictor Step (all points: inner and boundary)
    calc_velPRDCT(xPRDCT, xOLD, alpha*dt, t)
    advance_scalars(xPRDCT, xOLD, alpha*dt,                                 \
                    xOLD[:,:,0], xOLD[:,:,1], xOLD[:,:,2], xOLD[:,:,3],     \
                    xOLD[:,:,4], bx, by, xOLD[:,:,5])

    calc_bxby(xPRDCT[:,:,4], bxPRDCT, byPRDCT)
    calc_cur( xPRDCT[:,:,5], xPRDCT[:,:,4], curPRDCT)

    # (2): Max Characteristic Speeds of the Predicted State, for the Semi-Implicit Operator
    if (cSTEP is None or nstep - cSTEP >= cmaxEVERY):
        cSPEEDS[:] = calc_cMAX(cfl, xPRDCT[:,:,0], xPRDCT[:,:,5], xPRDCT[:,:,6], bxPRDCT, byPRDCT)
        cSTEP = nstep
    cvals = tuple(cSPEEDS) if semiLOG else (0., 0., 0., 0.)

    # (3): Corrector Step for Velocities
    for s in range(1,4):
        vRIGHT = calc_correctRIGHT(s, xOLD[:,:,s], xPRDCT, bxPRDCT, byPRDCT, curPRDCT, dt, t, cvals)
        calc_correctLEFT(s, vRIGHT, dt, cvals)
        velHALF[:,:,s-1] = (x[:,:,s] + xOLD[:,:,s])/2.

    # (4): Complete Time Advance for rho, psi, Bz, pressure with the half-step velocities
    advance_scalars(x, xOLD, dt,                                                    \
                    xPRDCT[:,:,0], velHALF[:,:,0], velHALF[:,:,1], velHALF[:,:,2],  \
                    xPRDCT[:,:,4], bxPRDCT, byPRDCT, xPRDCT[:,:,5])

    # (5): Add time advance terms to psi and Bz if resistivity is turned on:
    eta = resi_eta(t)
    if (eta > 0.):
        calc_resistivity(dt, eta)

    # (5b): Mass diffusion of the deviation from the initial (hydrostatic) density:
    if (rhoDIFF > 0.):
        nsub = diffusion_substeps(rhoDIFF, dt)
        for k in range(nsub):
            lapRHO = res_laplacian(x[:,:,0] - rhoINIT, rhoBOTLOG==False)    # (bottom row fixed with rhoBOTLOG)
            x[:,:,0] += (dt/nsub)*rhoDIFF*lapRHO
        x[:,:,6]  = x[:,:,0]*gasR*tempINIT

    # (6): Update the advanced/updated values of the Bx,By,J:
    calc_bxby(x[:,:,4], bx, by)
    calc_cur( x[:,:,5], x[:,:,4], cur)


#
def pres_grav(rho, p, i):
    # y-force density of pressure and gravity (to be divided by rho) at x-index i (I or 0)
    # and the inner y-points. With gravity, only the deviation from the hydrostatic
    # equilibrium is differenced, so that equilibrium is kept exactly.
    if (gravLOG==True):
        delRHO = rho[i] - rhoINIT[i]
        return ( gasR*tempINIT*DyJ(delRHO)                                          \
               + (delRHO[...,1:-1]*surfGRAV*(sunR**2)/(sunR + yy[J])**2) )
    else:
        return DyJ(p[i])


#
def calc_velPRDCT(xPRDCT, xOLD, cdt, t):
    # Calculates the first-order predictor values of the velocities at all points.
    # cdt = alpha*dt.

    rho, vx, vy, vz = xOLD[:,:,0], xOLD[:,:,1], xOLD[:,:,2], xOLD[:,:,3]
    bz, p           = xOLD[:,:,5], xOLD[:,:,6]
    rhoI            = rho[I,J]

    # (1): Inner points
    # vxPRDCT
    xPRDCT[I,J,1] = vx[I,J] - cdt*(                                         \
                        vx[I,J]*Dx(vx)                                      \
                      + vy[I,J]*Dy(vx)                                      \
                      + (Dx(p)/rhoI)                                        \
                      + ((cur[I,J,2]*by[I,J] - cur[I,J,1]*bz[I,J])/rhoI)    )

    # vyPRDCT:
    xPRDCT[I,J,2] = vy[I,J] - cdt*(                                         \
                        vx[I,J]*Dx(vy)                                      \
                      + vy[I,J]*Dy(vy)                                      \
                      + ((cur[I,J,0]*bz[I,J] - cur[I,J,2]*bx[I,J])/rhoI)    )
    xPRDCT[I,J,2] -= cdt*pres_grav(rho, p, I)/rhoI

    # vzPRDCT:
    xPRDCT[I,J,3] = vz[I,J] - cdt*(                                         \
                        vx[I,J]*Dx(vz)                                      \
                      + vy[I,J]*Dy(vz)                                      \
                      + ((cur[I,J,1]*bx[I,J] - cur[I,J,0]*by[I,J])/rhoI)    )

    # (2): Left-side (symmetry) boundary: vx = vz = 0
    xPRDCT[0,J,1] = +0.0
    xPRDCT[0,J,2] = vy[0,J] - cdt*(                                                 \
                        vy[0,J]*DyJ(vy[0])                                          \
                      + ((cur[0,J,0]*bz[0,J] - cur[0,J,2]*bx[0,J])/rho[0,J])        )
    xPRDCT[0,J,2] -= cdt*pres_grav(rho, p, 0)/rho[0,J]
    xPRDCT[0,J,3] = +0.0

    # (3): Top boundary (open): zero normal gradient
    d0, d1, d2 = dymCOEF[jT,0]
    for k in range(1,4):
        xPRDCT[iTOP,jT,k] = - ( (d1*xPRDCT[iTOP,jT-1,k] + d2*xPRDCT[iTOP,jT-2,k])/d0 )

    # (4): Right-side boundary (open): zero normal gradient
    e0, e1, e2 = dxmCOEF[iR,0]
    for k in range(1,4):
        xPRDCT[iR,jRS,k] = - ( (e1*xPRDCT[iR-1,jRS,k] + e2*xPRDCT[iR-2,jRS,k])/e0 )
    if (cornerLOG==True):
        xPRDCT[iR,jT,1:4] = xPRDCT[iR-1,jT-1,1:4]

    # (5): Bottom boundary: no converging flow, prescribed shear flow vz
    xPRDCT[:,0,1] = +0.0
    xPRDCT[:,0,2] = +0.0
    if (t <= tACC):
        velSHEAR = vzMAX*xx*np.exp(0.5*(1.0 - xx**2))
        xPRDCT[:,0,3] = vz[:,0] + cdt*(velSHEAR/tACC)
    elif (t>=tDEC and t<(tDEC+tDECRAMP)):
        velSHEAR = vzMAX*xx*np.exp(0.5*(1.0 - xx**2))
        xPRDCT[:,0,3] = vz[:,0] - cdt*(velSHEAR/tDECRAMP)
    elif (t>(tDEC+tDECRAMP)):
        xPRDCT[:,0,3] = +0.0
    else:
        xPRDCT[:,0,3] = vz[:,0]


#
def advance_scalars(out, base, cdt, rho, vx, vy, vz, psi, bx_, by_, bz):
    # Advances rho, psi, Bz and the pressure at all points:  out = base + cdt*RHS, with
    # the right-hand sides evaluated from the given fields. Used for both steps:
    #   predictor: out=xPRDCT, cdt=alpha*dt, fields at t_n
    #   advance:   out=x,      cdt=dt,       predicted fields and half-step velocities
    # Boundaries: left symmetric; top and right-side open; bottom line-tied.

    d0, d1, d2 = dymCOEF[jT,0]
    e0, e1, e2 = dxmCOEF[iR,0]

    ### ---- rho: continuity ---- ###
    o, b = out[:,:,0], base[:,:,0]
    fx, fy = rho*vx, rho*vy

    o[I,J]    = b[I,J] - cdt*( Dx(fx) + Dy(fy) )
    o[0,J]    = b[0,J] - cdt*( (dfdxc(1,0,vx[1,J],vx[0,J],-vx[1,J])*rho[0,J])       \
                             + DyJ(fy[0])                                           )
    if (rhoBOTLOG==True):
        # First row above the bottom: the y-mass-flux divergence from the fluxes at the half points
        # between rows 0-1 and 1-2, F = (rho*vy) there. With vy = 0 on the bottom, the centred
        # difference above carries no mass across rows 0-1; this does (Choe & Lee 1996).
        F01  = 0.25*(rho[:,0] + rho[:,1])*(vy[:,0] + vy[:,1])
        F12  = 0.25*(rho[:,1] + rho[:,2])*(vy[:,1] + vy[:,2])
        divF = (F12 - F01)/(0.5*(yy[2] - yy[0]))
        o[I,1] = b[I,1] - cdt*( DxI(fx[:,1]) + divF[I] )
        o[0,1] = b[0,1] - cdt*( (dfdxc(1,0,vx[1,1],vx[0,1],-vx[1,1])*rho[0,1]) + divF[0] )
    o[iTOP,jT] = b[iTOP,jT] - ( (d1*(o[iTOP,jT-1] - b[iTOP,jT-1])                   \
                               + d2*(o[iTOP,jT-2] - b[iTOP,jT-2]))/d0 )
    o[iR,jRS]  = b[iR,jRS]  - ( (e1*(o[iR-1,jRS] - b[iR-1,jRS])                     \
                               + e2*(o[iR-2,jRS] - b[iR-2,jRS]))/e0 )
    if (cornerLOG==True):
        o[iR,jT] = b[iR,jT] + (o[iR-1,jT-1] - b[iR-1,jT-1])
    if (rhoBOTLOG==True):
        o[:,0] = rhoINIT[:,0]
    else:
        o[:,0] = b[:,0] - cdt*( rho[:,0]*dfdyp(1,0,vy[:,2],vy[:,1],vy[:,0]) )

    ### ---- psi: d(psi)/dt = -v.grad(psi) ---- ###
    o, b = out[:,:,4], base[:,:,4]

    o[I,J]    = b[I,J] - cdt*( vx[I,J]*Dx(psi) + vy[I,J]*Dy(psi) )
    o[0,J]    = b[0,J] - cdt*( vy[0,J]*DyJ(psi[0]) )

        # top: x-advection (none at i=0); y-advection only for outflow (vy>0)
    derv = np.zeros(mxp-1)
    derv[1:] = vx[I,jT]*DxI(psi[:,jT])
    derv = np.where(vy[iTOP,jT] > 0.,                                                   \
                    derv + vy[iTOP,jT]*dfdym(1,jT,psi[iTOP,jT],psi[iTOP,jT-1],psi[iTOP,jT-2]), derv)
    o[iTOP,jT] = b[iTOP,jT] - cdt*derv

        # right side: y-advection (only for outflow at the top corner); x-advection only for outflow (vx>0)
    derv = np.zeros(myp-1)
    derv[:-1] = vy[iR,J]*DyJ(psi[iR])
    if (vy[iR,jT] > 0.):
        derv[-1] = vy[iR,jT]*dfdym(1,jT,psi[iR,jT],psi[iR,jT-1],psi[iR,jT-2])
    derv = np.where(vx[iR,jRS] > 0.,                                                    \
                    derv + vx[iR,jRS]*dfdxm(1,iR,psi[iR,jRS],psi[iR-1,jRS],psi[iR-2,jRS]), derv)
    o[iR,jRS] = b[iR,jRS] - cdt*derv

    o[:,0]    = b[:,0]          # line-tied

    ### ---- Bz: d(Bz)/dt = d(vz*Bx - vx*Bz)/dx + d(vz*By - vy*Bz)/dy ---- ###
    o, b = out[:,:,5], base[:,:,5]
    fx = vz*bx_ - vx*bz
    fy = vz*by_ - vy*bz

    o[I,J]    = b[I,J] + cdt*( Dx(fx) + Dy(fy) )

    dervx_1 = dfdxc(1,0,vz[1,J],0.0,-vz[1,J])
    dervx_2 = dfdxc(1,0,vx[1,J],0.0,-vx[1,J])
    dervy_1 = DyJ(bz[0])
    dervy_2 = DyJ(vy[0])
    o[0,J]    = b[0,J] + cdt*(    dervx_1*bx_[0,J]      \
                              -   dervx_2*bz[0,J]       \
                              -   dervy_1*vy[0,J]       \
                              -   dervy_2*bz[0,J]       )

    o[iTOP,jT] = - ( (d1*o[iTOP,jT-1] + d2*o[iTOP,jT-2])/d0 )
    o[iR,jRS]  = - ( (e1*o[iR-1,jRS]  + e2*o[iR-2,jRS])/e0 )
    if (cornerLOG==True):
        o[iR,jT] = o[iR-1,jT-1]

        # bottom, i=0 (vx = vy = 0 along the bottom and By = 0 at x = 0):
    derv_xa = dfdxc(1,0,vz[1,0],vz[0,0],-vz[1,0])
    derv_ya = dfdyp(1,0,vy[0,2],vy[0,1],+vy[0,0])
    o[0,0]    = b[0,0] + cdt*(  derv_xa*bx_[0,0]        \
                             -  derv_ya*bz[0,0]         )
        # bottom, i>0:
    IB = slice(1,mxp)
    derv_xa = Dx_out(bx_[:,0])
    derv_xb = Dx_out(vz[:,0])
    derv_ya = dfdyp(1,0,by_[IB,2],by_[IB,1],by_[IB,0])
    derv_yb = dfdyp(1,0,vz[IB,2],vz[IB,1],vz[IB,0])
    derv_yc = dfdyp(1,0,vy[IB,2],vy[IB,1],vy[IB,0])
    o[IB,0]   = b[IB,0] + cdt*(   derv_xa*vz[IB,0]      \
                              +   derv_xb*bx_[IB,0]     \
                              +   derv_ya*vz[IB,0]      \
                              +   derv_yb*by_[IB,0]     \
                              -   derv_yc*bz[IB,0]      )

    if (rhoFLOOR > 0.):
        np.maximum(out[:,:,0], rhoFLOOR*rhoINIT, out=out[:,:,0])

    ### ---- pressure (isothermal) ---- ###
    out[:,:,6] = out[:,:,0]*gasR*tempINIT


#
def calc_bxby(psi_IN, bx_IN, by_IN):
    # Calculates Bx = -d(psi)/dy and By = d(psi)/dx, differencing only the deviation
    # from the initial (potential) field.

    w = psi_IN - psiINIT

    bx_IN[:,:]   = - Dy_all(w) + bINIT[:,:,0]

    by_IN[:,0]   = 0.0 + bINIT[:,0,1]
    by_IN[0,1:]  = 0.0 + bINIT[0,1:,1]
    by_IN[1:,1:] = Dx_out(w[:,1:]) + bINIT[1:,1:,1]


#
def calc_cur(bz_IN, psi_IN, cur_IN):
    # Calculates the current values of the current density components.

    w = psi_IN - psiINIT

    # Calculate jx = dBz/dy: ---------------------------
    cur_IN[:,:,0]  = Dy_all(bz_IN)

    # Calculate jy = -dBz/dx: --------------------------
    cur_IN[0,:,1]  = + 0.0
    cur_IN[1:,:,1] = - Dx_out(bz_IN)

    # Calculate jz = lap(w): ---------------------------
    cur_IN[I,J,2]  = Dx(w,2) + Dy(w,2)

        # jz left-side boundary:
    cur_IN[0,J,2]  =   dfdxc(2,0,w[1,J],w[0,J],w[1,J])                  \
                     + DyJ(w[0],2)
    cur_IN[0,jT,2] =   dfdxc(2,0,w[1,jT],w[0,jT],w[1,jT])               \
                     + dfdym(2,jT,w[0,jT],w[0,jT-1],w[0,jT-2])

        # jz top boundary:
    cur_IN[I,jT,2] =   DxI(w[:,jT],2)                                   \
                     + dfdym(2,jT,w[I,jT],w[I,jT-1],w[I,jT-2])
    cur_IN[iR,jT,2] =  dfdxm(2,iR,w[iR,jT],w[iR-1,jT],w[iR-2,jT])       \
                     + dfdym(2,jT,w[iR,jT],w[iR,jT-1],w[iR,jT-2])

        # jz right-side boundary:
    cur_IN[iR,J,2] =   dfdxm(2,iR,w[iR,J],w[iR-1,J],w[iR-2,J])          \
                     + DyJ(w[iR],2)

        # jz bottom boundary (origin only; w = 0 along the line-tied bottom):
    cur_IN[0,0,2]  = + dfdyp(2,0,w[0,2],w[0,1],w[0,0])


#
def calc_cMAX(cfl, rhoPRDCT, bzPRDCT, presPRDCT, bxPRDCT, byPRDCT):
    # Calculates the maximum characteristic speed values: cx, cy, cz, cs
    # (of the predicted state; stops the run if that state is no longer physical, since a NaN
    # speed would otherwise pass the speed-of-light check and break the corrector matrices).

    bad = ~(rhoPRDCT > 0.)
    for f in (bzPRDCT, presPRDCT, bxPRDCT, byPRDCT):
        bad |= ~np.isfinite(f)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        crash_plot(cfl)
        raise FloatingPointError("Predicted state: non-finite value or non-positive density at grid point (%i,%i) "
                                 "(x=%.4f, y=%.4f): step %i, sim time %.5f, shear %.5f."
                                 %(i, j, xx[i], yy[j], nstep, timeSIM, shearMAX))

    sqRHO = np.sqrt(rhoPRDCT)
    cxMAX = np.max(np.abs(bxPRDCT/sqRHO))
    cyMAX = np.max(np.abs(byPRDCT/sqRHO))
    czMAX = np.max(np.abs(bzPRDCT/sqRHO))
    csMAX = np.max(np.sqrt(adbtCONS*presPRDCT/rhoPRDCT))

    if (cxMAX>cLIGHT or cyMAX>cLIGHT or czMAX>cLIGHT or csMAX>cLIGHT):
        crash_plot(cfl)
        print("Sim time: %.5f; Sim shear: %.5f" %(timeSIM,shearMAX))
        raise ValueError('A characteristic MHD speed exceeds speed of light.')

    return cxMAX, cyMAX, czMAX, csMAX


#
def semi_coefs(s, cvals):
    # Semi-implicit coefficients (C1 of d2/dx2, C2 of d2/dy2) for velocity component s.
    cx, cy, cz, cs = cvals
    if (s==1):
        return cy**2 + cz**2 + cs**2, cy**2
    elif (s==2):
        return cx**2, cz**2 + cx**2 + cs**2
    else:
        return cx**2, cy**2


#
def calc_cMATRIX(s, dt, cCOEF1, cCOEF2):
    # Builds the C.S.C coefficient matrix of the left side of the velocity corrector step
    # for velocity component s. Row/column r = i*myp + j is grid point (i,j).

    def diag_COEF(dxx, dyy, s2):        # coef of v(i,j)
        val = 1.0 - (dt**2)*(cCOEF1*dxx + cCOEF2*dyy)
        if (visc1LOG==True): val = val + (- dt*viscCOEF1*(dxx + dyy))
        if (visc2LOG==True): val = val + (- dt*viscCOEF2*s2*(dxx + dyy))
        return val

    def off_COEF(cCOEF, d, s2):         # coef of a neighbour; d: its 2nd-derivative stencil coef
        val = - (dt**2)*cCOEF*d
        if (visc1LOG==True): val = val + (- dt*viscCOEF1*d)
        if (visc2LOG==True): val = val + (- dt*viscCOEF2*s2*d)
        return val

    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r.ravel())
        cols.append(c.ravel())
        vals.append(np.broadcast_to(v, r.shape).ravel())

    ii, jj = np.arange(mxp), np.arange(myp)

    # (a) Bottom B.C.: v(i,0) prescribed
    rB = ii*myp
    add(rB, rB, 1.0)

    # (b) Left-Side B.C.: vx = vz = 0; vy symmetric (ghost point v(-1,j) = v(1,j))
    rL = jj[1:-1]
    if (s==1 or s==3):
        add(rL, rL, 1.0)
    else:
        a0, a1, a2 = dxcCOEF[0,1]
        s2L = s2COEF[0,J]
        add(rL, rL,     diag_COEF(a1, dycCOEF[J,1,1], s2L))         # coef for v(0,j)
        add(rL, rL+1,   off_COEF(cCOEF2, dycCOEF[J,1,0], s2L))      # coef for v(0,j+1)
        add(rL, rL-1,   off_COEF(cCOEF2, dycCOEF[J,1,2], s2L))      # coef for v(0,j-1)
        add(rL, rL+myp, off_COEF(cCOEF1, a0 + a2, s2L))             # coef for v(0+1,j)

    # (c) Top B.C.: zero normal gradient (all i; with cornerLOG the corner copies v(mxp-2,myp-2))
    rT = ii*myp + jT
    if (cornerLOG==True):
        rT = rT[:-1]
        rC = np.array([iR*myp + jT])
        add(rC, rC,       1.0)            # coef for v(mxp-1,myp-1)
        add(rC, rC-myp-1, -1.0)           # coef for v(mxp-2,myp-2)
    add(rT, rT,   dymCOEF[jT,0,0])        # coef for v(i,myp-1)
    add(rT, rT-1, dymCOEF[jT,0,1])        # coef for v(i,myp-2)
    add(rT, rT-2, dymCOEF[jT,0,2])        # coef for v(i,myp-3)

    # (d) Right-Side B.C.: zero normal gradient (j = 1..myp-2)
    rR = iR*myp + jj[1:-1]
    add(rR, rR,       dxmCOEF[iR,0,0])    # coef for v(mxp-1,j)
    add(rR, rR-myp,   dxmCOEF[iR,0,1])    # coef for v(mxp-2,j)
    add(rR, rR-2*myp, dxmCOEF[iR,0,2])    # coef for v(mxp-3,j)

    # (e) All Inner Points:
    rI  = ii[I,None]*myp + jj[None,J]
    ax0, ax1, ax2 = dxcCOEF[I,1,0][:,None], dxcCOEF[I,1,1][:,None], dxcCOEF[I,1,2][:,None]
    ay0, ay1, ay2 = dycCOEF[J,1,0][None,:], dycCOEF[J,1,1][None,:], dycCOEF[J,1,2][None,:]
    s2I = s2COEF[I,J]
    add(rI, rI,     diag_COEF(ax1, ay1, s2I))       # coef for v(i,j)
    add(rI, rI+1,   off_COEF(cCOEF2, ay0, s2I))     # coef for v(i,j+1)
    add(rI, rI-1,   off_COEF(cCOEF2, ay2, s2I))     # coef for v(i,j-1)
    add(rI, rI+myp, off_COEF(cCOEF1, ax0, s2I))     # coef for v(i+1,j)
    add(rI, rI-myp, off_COEF(cCOEF1, ax2, s2I))     # coef for v(i-1,j)

    N = mxp*myp
    return csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N,N))


#
def get_LU(s, dt, cvals):
    # LU factorization of the corrector matrix of velocity s, reused while its coefficients
    # are unchanged (always, with semiLOG off; between updates, with cmaxEVERY > 1).
    cCOEF1, cCOEF2 = semi_coefs(s, cvals)
    key = (s==2, dt, cCOEF1, cCOEF2)        # vx and vz share a matrix when their coefs agree
    if key not in luCACHE:
        if (len(luCACHE) >= 3):
            luCACHE.clear()
        # MMD_AT_PLUS_A suits these 5-point-stencil matrices: ~1.7x faster than SciPy's default
        # COLAMD ordering, with half the fill-in (solutions agree to rounding error).
        luCACHE[key] = splu(calc_cMATRIX(s, dt, cCOEF1, cCOEF2), permc_spec="MMD_AT_PLUS_A")
    return luCACHE[key]


#
def calc_correctRIGHT(s, v_old, xPRDCT, bxPRDCT, byPRDCT, curPRDCT, dt, t, cvals):
    # Calculates explicitly the right-side of the corrector equations for the velocities.
    # s in the index referring to the velocities in the xOLD and xPRDCT arrays.
    # Top and right-side rows stay 0 (zero normal gradient), as do the left-side rows of vx, vz.

    cCOEF1, cCOEF2 = semi_coefs(s, cvals)
    rhoP, vxP, vyP  = xPRDCT[:,:,0], xPRDCT[:,:,1], xPRDCT[:,:,2]
    bzP, pP, vsP    = xPRDCT[:,:,5], xPRDCT[:,:,6], xPRDCT[:,:,s]
    rhoI            = rhoP[I,J]
    vRIGHT          = np.zeros((mxp,myp), dtype=np.double)

    # (1) Inner points:
    derv2_v_x = Dx(v_old,2)
    derv2_v_y = Dy(v_old,2)

    v_right = v_old[I,J] - dt*(vxP[I,J]*Dx(vsP) + vyP[I,J]*Dy(vsP))

    if (s==1):
        term_help = Dx(pP) - (curPRDCT[I,J,1]*bzP[I,J] - curPRDCT[I,J,2]*byPRDCT[I,J])
        v_right -= dt*term_help/rhoI
        v_right -= dt**2*(cCOEF1*derv2_v_x + cCOEF2*derv2_v_y)

    elif (s==2):
        term_help = - (curPRDCT[I,J,2]*bxPRDCT[I,J] - curPRDCT[I,J,0]*bzP[I,J])
        v_right -= dt*term_help/rhoI
        v_right -= dt**2*(cCOEF1*derv2_v_x + cCOEF2*derv2_v_y)
        v_right -= dt*pres_grav(rhoP, pP, I)/rhoI

    elif (s==3):
        term_help = - (curPRDCT[I,J,0]*byPRDCT[I,J] - curPRDCT[I,J,1]*bxPRDCT[I,J])
        v_right -= dt*term_help/rhoI
        v_right -= dt**2*(cCOEF1*derv2_v_x + cCOEF2*derv2_v_y)

    vRIGHT[I,J] = v_right

    # (2) Left-side boundary for vy:
    if (s==2):
        derv2_v_x = dfdxc(2,0,v_old[1,J],v_old[0,J],v_old[1,J])
        derv2_v_y = DyJ(v_old[0],2)

        v_right = v_old[0,J] - dt*(vyP[0,J]*DyJ(vyP[0]))

        term_help = - (curPRDCT[0,J,2]*bxPRDCT[0,J] - curPRDCT[0,J,0]*bzP[0,J])
        v_right -= dt*term_help/rhoP[0,J]
        v_right -= dt**2*(cCOEF1*derv2_v_x + cCOEF2*derv2_v_y)
        v_right -= dt*pres_grav(rhoP, pP, 0)/rhoP[0,J]

        vRIGHT[0,J] = v_right

    # (3) Bottom boundary: vx = vy = 0 (no converging flow); vz is the shear flow at t+dt
    if (s==3):
        vRIGHT[:,0] = shear_factor(t+dt)*vzMAX*xx*np.exp(0.5*(1.0-xx**2))

    return vRIGHT


#
def calc_correctLEFT(s, vRIGHT, dt, cvals):
    # Solves the advanced velocities (left-side of corrector equations) semi-implicitly from the
    # explicitly calculated right-side (vRIGHT) using SciPy's sparse LU decomposition.

    cLU_DEC = get_LU(s, dt, cvals)
    x[:,:,s] = cLU_DEC.solve(np.ravel(vRIGHT, order='C')).reshape(mxp,myp)


#
def res_laplacian(f, bottomLOG):
    # The Laplacian of the resistive terms, at all points. Bottom row only if bottomLOG
    # (psi is fixed on the line-tied bottom boundary; Bz is not).
    lap = np.zeros((mxp,myp), dtype=np.double)

    lap[I,J]    = Dx(f,2) + Dy(f,2)
        # left-side:
    lap[0,J]    = dfdxc(2,0,f[1,J],f[0,J],f[1,J]) + DyJ(f[0],2)
        # top:
    lap[0,jT]   = dfdxp(2,0,f[2,jT],f[1,jT],f[0,jT]) + dfdym(2,jT,f[0,jT],f[0,jT-1],f[0,jT-2])
    lap[I,jT]   = DxI(f[:,jT],2) + dfdym(2,jT,f[I,jT],f[I,jT-1],f[I,jT-2])
        # right-side:
    lap[iR,J]   = dfdxm(2,iR,f[iR,J],f[iR-1,J],f[iR-2,J]) + DyJ(f[iR],2)
    lap[iR,jT]  = dfdxm(2,iR,f[iR,jT],f[iR-1,jT],f[iR-2,jT]) + dfdym(2,jT,f[iR,jT],f[iR,jT-1],f[iR,jT-2])
        # bottom:
    if (bottomLOG==True):
        lap[0,0]    = dfdxc(2,0,f[1,0],f[0,0],f[1,0]) + dfdyp(2,0,f[0,2],f[0,1],f[0,0])
        lap[I,0]    = DxI(f[:,0],2) + dfdyp(2,0,f[I,2],f[I,1],f[I,0])
        # outer corner: mirror (zero-gradient) stencils. One-sided second derivatives in both x and y
        # here amplify the corner value at the rate eta/dy^2 (unstable for explicit diffusion).
        lap[iR,0]   = (2.*(f[iR-1,0]-f[iR,0])/(xx[iR]-xx[iR-1])**2
                       + 2.*(f[iR,1]-f[iR,0])/(yy[1]-yy[0])**2)
    return lap


#
def resi_eta(t):
    # Resistivity during the step that starts at time t: resiCOEF throughout if resiLOG; else 0
    # until tRESI, then rising linearly to resiCOEF over tRESIRAMP.
    if (resiLOG==True):
        return resiCOEF
    if (t <= tRESI):
        return 0.0
    if (tRESIRAMP <= 0. or t >= tRESI + tRESIRAMP):
        return resiCOEF
    return resiCOEF*(t - tRESI)/tRESIRAMP


#
def diffusion_substeps(coef, dt):
    # Substeps for an explicit diffusion term: stable for coef*dt_sub*(2/dx_min^2 + 2/dy_min^2) <= 1 (80% of it).
    return max(1, int(np.ceil(coef*dt*(2./dx_min**2 + 2./dy_min**2)/0.8)))


#
def calc_resistivity(dt, eta):
    # Adds the resistive terms d(psi)/dt = eta*lap(psi) and d(Bz)/dt = eta*lap(Bz), in substeps if needed.
    nsub = diffusion_substeps(eta, dt)
    for k in range(nsub):
        lapPSI = res_laplacian(x[:,:,4], False)
        lapBZ  = res_laplacian(x[:,:,5], True)
        x[:,:,4] += (dt/nsub)*eta*lapPSI
        x[:,:,5] += (dt/nsub)*eta*lapBZ


#
def record(dt):
    # Records all simulated variables in a byte file (same layout as V1.12/V1.13):
    #   [:,:,0:7] = x;  [:,:,7] = Bx;  [:,:,8] = By;  [:,:,9:12] = J
    # and the step, time, shear and settings in a .json file next to it (read on restart).

    xALL = np.concatenate((x, bx[:,:,None], by[:,:,None], cur), axis=2)

    filename = "%s_n%i" %(runNAME, nstep)
    with open(filename,"wb") as recordFILE:
        np.save(recordFILE,xALL)

    meta = {"runNAME": runNAME, "nstep": int(nstep), "timeSIM": float(timeSIM), "shearMAX": float(shearMAX),
            "dt": float(dt), "cfl": cfl, "alpha": alpha, "mxp": mxp, "myp": myp,
            "xmax": float(xx[-1]), "ymax": float(yy[-1]), "dxAXIS": dxAXIS, "rAXIS": rAXIS,
            "semiLOG": semiLOG, "cmaxEVERY": cmaxEVERY, "gravLOG": gravLOG,
            "rhoBOTLOG": rhoBOTLOG, "cornerLOG": cornerLOG, "rhoFLOOR": rhoFLOOR, "rhoDIFF": rhoDIFF,
            "visc1LOG": visc1LOG, "viscCOEF1": viscCOEF1, "visc2LOG": visc2LOG, "viscCOEF2": viscCOEF2,
            "visc2SCALE": visc2SCALE, "resiLOG": resiLOG, "resiCOEF": resiCOEF,
            "tRESI": tRESI, "tRESIRAMP": tRESIRAMP, "eta": resi_eta(timeSIM),
            "vzMAX": vzMAX, "tACC": tACC, "tDEC": tDEC, "tDECRAMP": tDECRAMP}
    with open(filename + ".json", "w") as metaFILE:
        json.dump(meta, metaFILE, indent=1)


#
def init_plots():
    # Grid and initial-state sanity plots (showINITPLOTS).
    fig, ax = plt.subplots(2, 2, figsize=(11.0,8.0))

    ax[0,0].plot(dx, label=r'$dx$')
    ax[0,0].plot(dy, label=r'$dy$')
    ax[0,0].set_xlabel('grid index')
    ax[0,0].legend()
    ax[0,0].set_title("Grid Spacing")

    pc = ax[0,1].pcolormesh(xxx, yyy, s2COEF.T)
    fig.colorbar(pc, ax=ax[0,1])
    ax[0,1].set_title("Smoothing Profile s2COEF")

    ax[1,0].plot(yy, rhoINIT[0,:], color='r')
    ax[1,0].set_xlabel(r'$y$')
    ax[1,0].set_title("Initial Density")

    alfvenPROFILE = np.sqrt(bINIT[:,:,0]**2 + bINIT[:,:,1]**2)/np.sqrt(rhoINIT)
    pc = ax[1,1].pcolormesh(xxx, yyy, alfvenPROFILE.T, cmap='brg')
    fig.colorbar(pc, ax=ax[1,1])
    ax[1,1].set_xlabel(r'$x$')
    ax[1,1].set_ylabel(r'$y$')
    ax[1,1].set_title("Initial Alfven Speed Profile")

    fig.tight_layout()
    plt.show()


#
def mirror(f, sign=+1.0):
    # Extends f(x>=0,y) to the full domain by its symmetry about x=0 (sign=-1: odd in x).
    return np.concatenate((sign*f[::-1], f[1:]), axis=0)


#
def diagnostic_plotter(cfl):

    f_size = 9.0
    fig = plt.figure(figsize=(12.00,6.00))
    fig.suptitle("%s | vis1,vis2=1/%g,1/%g | eta=%.2g | shear=%.5f | cfl=%.3f"
                 %(runNAME, 1./viscCOEF1, 1./viscCOEF2, resi_eta(timeSIM), shearMAX, cfl), fontsize=15)

    xxxDOUBLE = np.concatenate((-xx[:0:-1], xx, [xx[-1] + (xx[-1] - xx[-2])]))

    panels = [("Vx",   mirror(x[:,:,1], -1.),         'rainbow'),
              ("Vy",   mirror(x[:,:,2]),              'rainbow'),
              ("Vz",   mirror(x[:,:,3], -1.),         'rainbow'),
              ("dRho", mirror(x[:,:,0] - rhoINIT),    'rainbow'),
              ("Bz",   mirror(x[:,:,5]),              'rainbow'),
              ("Psi",  mirror(x[:,:,4]),              'brg')]

    for k, (name, fDOUBLE, cmap) in enumerate(panels):
        ax = fig.add_subplot(2, 3, k+1, aspect='equal')
        if (name=="Psi"):
            levels = 25
            ax.contour(xxxDOUBLE[0:-1], yy, mirror(psiINIT).T, levels, colors='gray', linewidths=0.6, linestyles=':')
            ax.contour(xxxDOUBLE[0:-1], yy, fDOUBLE.T, levels, colors='k', linewidths=0.6)
        pc = ax.pcolormesh(xxxDOUBLE, yyy, fDOUBLE.T, cmap=cmap, rasterized=True)
        fig.colorbar(pc, ax=ax)
        ax.set_title("{a} at Step: {b}" .format(a=name, b=nstep))
        if (k >= 3):   ax.set_xlabel(r'$x$', fontsize=f_size+0.2)
        if (k%3 == 0): ax.set_ylabel(r'$y$', fontsize=f_size+0.2)

    filename = "%s_n%i" %(runNAME, nstep)
    fig.savefig('%s.eps' %filename, format='eps', bbox_inches='tight', dpi=400)
    plt.close(fig)


# ------
if __name__ == "__main__":
    main()
