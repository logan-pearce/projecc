from datetime import date

import numpy as np
import astropy.units as u
import astropy.constants as c

def update_progress(n,max_value):
    ''' Create a progress bar
    
    Args:
        n (int): current count
        max_value (int): ultimate values
    
    Returns:
        None.

    '''
    import sys
    barLength = 20 # Modify this to change the length of the progress bar
    status = ""
    progress = np.round(float(n/max_value),decimals=2)
    if isinstance(progress, int):
        progress = float(progress)
    if not isinstance(progress, float):
        progress = 0
        status = "error: progress var must be float\r\n"
    if progress < 0:
        progress = 0
        status = "Halt...\r\n"
    #if progress >= 1.:
    #    progress = 1
    #    status = "Done...\r\n"
    if n == max_value:
        progress = 1
        status = "Done...\r\n"
    block = int(round(barLength*progress))
    text = "\r{0}% ({1} of {2}): |{3}|  {4}".format(np.round(progress*100,decimals=1), 
                                                  n, 
                                                  max_value, 
                                                  "#"*block + "-"*(barLength-block), 
                                                  status)
    sys.stdout.write(text)
    sys.stdout.flush()

def KeplersConstant(m1,m2):
    '''Compute Kepler's constant for two gravitationally bound masses k = G*m1*m2/(m1+m2) = G + (m1+m2)
        Inputs:
            m1,m2 (arr,flt): masses of the two objects in solar masses.  Must be astropy objects
        Returns:
            Kepler's constant in m^3 s^(-2)
    '''
    import astropy.constants as c
    import astropy.units as u
    m1 = m1.to(u.Msun)
    m2 = m2.to(u.Msun)
    mu = c.G*m1*m2
    m = (1/m1 + 1/m2)**(-1)
    kep = mu/m
    return kep.to((u.m**3)/(u.s**2))

def period(a,m):
    """Calculate the orbital period using Kepler's third law.

    Args:
        a (float or numpy.ndarray): Semi-major axis in astronomical units.
        m (float or numpy.ndarray): Total mass in solar masses.

    Returns:
        float or numpy.ndarray: Orbital period in years.
    """
    import numpy as np
    import astropy.units as u
    try:
        a = a.to(u.AU)
        m = m.to(u.Msun)
    except:
        pass
    P = np.sqrt((a**3)/m)
    try:
        P = P.value
    except:
        pass
    return P

def PeriodToSMA(P,m):
    """Calculate the semi-major axis using Kepler's third law.

    Args:
        P (float or numpy.ndarray): Orbital period in years.
        m (float or numpy.ndarray): Total mass in solar masses.

    Returns:
        float or numpy.ndarray: Semi-major axis in astronomical units.
    """
    import numpy as np
    import astropy.units as u
    try:
        P = P.to(u.yr)
        m = m.to(u.Msun)
    except:
        pass
    sma = ((P**2)*m) ** (1/3)
    try:
        sma = sma.value
    except:
        pass
    return sma


def MeanAnomToT0(MeanAnomaly, Period, RefEpoch = 2016, AfterDate = None):
    ''' Convert mean anomaly to epoch of periastron passage (T_0) for a given refence epoch.
    Args:
        MeanAnomaly (arr): Mean Anomaly in radians
        Period (arr): orbit period in years
        RefEpoch (flt): reference epoch for T0 in decimal years
        AfterDate (flt): T0 will be the first periastron passage after this date in decimal years

    Returns:
        arr: epoch of periastron passage in decimal years
    '''
    tau = MeanAnomaly / (2*np.pi)
    T0 = RefEpoch - (tau * Period)
    if AfterDate is not None:
        num_periods = (AfterDate - T0) / Period
        num_periods = np.ceil(num_periods)
        T0 += num_periods * Period
    return T0

def T0ToMeanAnom(T0, Period, RefEpoch = 2016):
    ''' Convert epoch of periastron passage (T0) to mean anomaly in radians
    Args:
        T0 (arr): epoch of periastron passage in decimal years
        Period (arr): orbit period in years
        RefEpoch (flt): reference epoch for T0 in decimal years
    Returns:
        arr: Mean Anomaly in radians
    '''
    tau = (RefEpoch - T0) / Period
    tau %= 1

    return tau * (2 * np.pi)

def NielsenPrior(Nsamples):
    ''' Prior on eccentricity derived from long period RV, from Nielsen et al. 2019

    Returns:
        numpy.ndarray: Eccentricity samples drawn from the Nielsen et al. prior.
    '''
    e = np.linspace(1e-3,0.95,Nsamples)
    P = (2.1 - (2.2*e))
    P = P/np.sum(P)
    ecc = np.random.choice(e, size = Nsamples, p = P)
    return ecc

def DrawOrbits(number, EccNielsenPrior = False, DrawLON = True, DrawSMA = True, SMALowerBound = 0, SMAUpperBound = 3,
                FixedSMA = 100*u.AU):
    ''' Draw N sets of orbital elements from prior distributions:
            semi-major axis: LogUnif[LowerBound,UpperBound] (or fixed at 100 AU for OFTI application)
            eccentricity: Unif[0,1] or Linearly Descending
            inclination: cos(inc) Unif[-1,1]
            argument of periastron: Unif[0,2pi]
            longitude of nodes: Unif[0,2pi] (or fixed at 0 for OFTI application)
            mean anomaly: Unif[0,2pi]
    Args:
        number (int): Number of sets of elements to draw
        EccNielsenPrior (bool): if True, draw eccentricity from linearly descending prior. \
            If false, draw from uniform prior
        DrawLON (bool): If true, draw longitude of nodes from Unif[0,360] deg.  If false, \
            all LON values eill be zero
        DrawSMA (bool): If true, draw semi-major axis values from log uniform prior from \
            lower to upper bounds (in log space) in AU.  If false, all SMA values will be 100 AU.
        FixedSMA (astropy unit object): If DrawSMA = False, supply a value of SMA as an astropy unit object
    Returns:
        arr: array of N sma values in AU
        arr: array of eccentricity values
        arr: array of inclination values in degrees
        arr: array pf argument of periastron values in degrees
        arr: array of longitude of nodes values in degrees
        arr: array of mean anomaly values
    
    Written by Logan Pearce, 2019
    '''
    import astropy.units as u
    import numpy as np
    if DrawSMA:
        sma = 10 ** np.random.uniform(SMALowerBound,SMAUpperBound,number)
    else:
        sma = FixedSMA.to(u.AU)
        sma = np.array(np.linspace(sma,sma,number))
    # Eccentricity:
    if EccNielsenPrior:
        from projecc import NielsenPrior
        ecc = NielsenPrior(number)
    else:
        ecc = np.random.uniform(0.0,1.0,number)
    # Inclination in radians:
    cosi = np.random.uniform(-1.0,1.0,number)  #Draws sin(i) from a uniform distribution.  Inclination
    # is computed as the arccos of cos(i):
    inc = np.degrees(np.arccos(cosi))
    # Argument of periastron in degrees:
    argp = np.random.uniform(0.0,360.0,number)
    # Long of nodes:
    if DrawLON:
        lon = np.random.uniform(0.0,360.0,number)
    else:
        lon = np.degrees(0.0)
        lon = np.array([lon]*number)
    # orbit fraction (fraction of orbit completed at observation date since reference date)
    meananom = np.random.uniform(0.0,1.0,number) * 2 * np.pi
    return sma, ecc, inc, argp, lon, meananom

def EccentricityAnomaly(E,e,M):
    """Evaluate the Kepler equation residual for eccentric anomaly.

    Args:
        E (float or numpy.ndarray): Eccentric anomaly in radians.
        e (float or numpy.ndarray): Orbital eccentricity.
        M (float or numpy.ndarray): Mean anomaly in radians.

    Returns:
        float or numpy.ndarray: Residual ``E - e * sin(E) - M``.
    """
    import numpy as np
    return E - (e*np.sin(E)) - M

def NRSolve(f, M0, e, h):
    ''' Newton-Raphson solver for eccentricity anomaly
    Inputs: 
        f (function): function to solve (transcendental ecc. anomaly function)
        M0 (float): mean anomaly
        e (float): eccentricity
        h (float): termination criteria for solver
    Returns: nextE (float): converged solution for eccentric anomaly
        Written by Logan Pearce, 2019
    '''
    import numpy as np
    from projecc import EccentricityAnomaly
    if M0 / (1.-e) - np.sqrt( ( (6.*(1-e)) / e ) ) <= 0:
        E0 = M0 / (1.-e)
    else:
        E0 = (6. * M0 / e) ** (1./3.)
    lastE = E0
    nextE = lastE + 10* h 
    number=0
    while (abs(lastE - nextE) > h) and number < 1001: 
        new = f(nextE,e,M0) 
        lastE = nextE
        nextE = lastE - new / (1.-e*np.cos(lastE)) 
        number=number+1
        if number >= 1000:
            nextE = float('NaN')
    return nextE

def DanbySolve(f, M0, e, h, maxnum=50):
    """Solve Kepler's equation using vectorized Danby iterations.

    The inputs are broadcast together and all active elements are updated
    simultaneously. Elements that have not converged after ``maxnum``
    iterations use the Mikkola solver.

    Args:
        f (callable): Kepler-equation residual function that accepts arrays.
        M0 (float or array-like): Mean anomaly in radians.
        e (float or array-like): Orbital eccentricity.
        h (float): Convergence tolerance for the eccentric-anomaly update.
        maxnum (int, optional): Maximum Danby iterations before falling back to
            Mikkola's solver. Defaults to 50.

    Returns:
        float or numpy.ndarray: Eccentric anomaly. Returns a float when both
        inputs are scalar; otherwise returns an array with their broadcast
        shape.
    """
    import numpy as np
    mean_anomaly, eccentricity = np.broadcast_arrays(
        np.asarray(M0, dtype=float), np.asarray(e, dtype=float)
    )
    scalar_input = mean_anomaly.ndim == 0
    output_shape = mean_anomaly.shape
    mean_anomaly = mean_anomaly.reshape(-1)
    eccentricity = eccentricity.reshape(-1)

    eccentric_anomaly = (
        mean_anomaly
        + np.sign(np.sin(mean_anomaly)) * 0.85 * eccentricity
    )
    previous_anomaly = eccentric_anomaly.copy()
    eccentric_anomaly = previous_anomaly + 10 * h
    converged = np.zeros(mean_anomaly.shape, dtype=bool)

    for _ in range(maxnum):
        active = ~converged
        if not np.any(active):
            break

        current_anomaly = eccentric_anomaly[active]
        previous = previous_anomaly[active]
        active_eccentricity = eccentricity[active]
        active_mean_anomaly = mean_anomaly[active]
        residual = f(
            current_anomaly, active_eccentricity, active_mean_anomaly
        )
        first_derivative = 1.0 - active_eccentricity * np.cos(previous)
        second_derivative = active_eccentricity * np.sin(previous)
        third_derivative = active_eccentricity * np.cos(previous)

        delta_newton = -residual / first_derivative
        delta_halley = -residual / (
            first_derivative + 0.5 * second_derivative * delta_newton
        )
        delta_danby = -residual / (
            first_derivative
            + 0.5 * second_derivative * delta_halley
            + (1.0 / 6.0) * third_derivative * delta_halley**2
        )

        previous_anomaly[active] = current_anomaly
        eccentric_anomaly[active] = current_anomaly + delta_danby
        converged[active] = (
            np.isfinite(delta_danby) & (np.abs(delta_danby) <= h)
        )

    unconverged = ~converged
    if np.any(unconverged):
        eccentric_anomaly[unconverged] = MikkolaSolve(
            mean_anomaly[unconverged], eccentricity[unconverged]
        )

    if scalar_input:
        return float(eccentric_anomaly[0])
    return eccentric_anomaly.reshape(output_shape)

def MikkolaSolve(M,e):
    ''' Analytic solver for eccentricity anomaly from Mikkola 1987. Most efficient
        when M near 0/2pi and e >= 0.95.
    Inputs: 
        M (float): mean anomaly
        e (float): eccentricity
    Returns: eccentric anomaly
        Written by Logan Pearce, 2020
    '''
    # Constants:
    alpha = (1 - e) / ((4.*e) + 0.5)
    beta = (0.5*M) / ((4.*e) + 0.5)
    ab = np.sqrt(beta**2. + alpha**3.)
    z = np.abs(beta + ab)**(1./3.)

    # Compute s:
    s1 = z - alpha/z
    # Compute correction on s:
    ds = -0.078 * (s1**5) / (1 + e)
    s = s1 + ds

    # Compute E:
    E0 = M + e * ( 3.*s - 4.*(s**3.) )

    # Compute final correction to E:
    sinE = np.sin(E0)
    cosE = np.cos(E0)

    f = E0 - e*sinE - M
    fp = 1. - e*cosE
    fpp = e*sinE
    fppp = e*cosE
    fpppp = -fpp

    dx1 = -f / fp
    dx2 = -f / (fp + 0.5*fpp*dx1)
    dx3 = -f / ( fp + 0.5*fpp*dx2 + (1./6.)*fppp*(dx2**2) )
    dx4 = -f / ( fp + 0.5*fpp*dx3 + (1./6.)*fppp*(dx3**2) + (1./24.)*(fpppp)*(dx3**3) )

    return E0 + dx4

def RotateZ(vector,theta):
    """ Rotate a 3D vector about the +z axis
        Inputs:
            vector: 3d vector array
            theta [rad]: angle to rotate the vector about
        Returns: rotated vector
    """
    import numpy as np
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
               [np.sin(theta), np.cos(theta), 0],
               [0, 0, 1]
              ], dtype = object)
    if np.ndim(vector) == 1:
        out = np.zeros(3)
        out[0] = R[0,0]*vector[0] + R[0,1]*vector[1] + R[0,2]*vector[2]
        out[1] = R[1,0]*vector[0] + R[1,1]*vector[1] + R[1,2]*vector[2]
        out[2] = R[2,0]*vector[0] + R[2,1]*vector[1] + R[2,2]*vector[2]
        
    else:
        out = np.zeros((3,vector.shape[1]))
        out[0] = R[0,0]*vector[0,:] + R[0,1]*vector[1,:] + R[0,2]*vector[2,:]
        out[1] = R[1,0]*vector[0,:] + R[1,1]*vector[1,:] + R[1,2]*vector[2,:]
        out[2] = R[2,0]*vector[0,:] + R[2,1]*vector[1,:] + R[2,2]*vector[2,:]
    
    return out

def RotateX(vector,theta):
    """ Rotate a 3D vector about the +x axis
        Inputs:
            vector: 3d vector array
            theta [rad]: angle to rotate the vector about
        Returns: rotated vector
    """
    import numpy as np
    if np.ndim(vector) == 1:
        R = np.array([[1., 0., 0.],
              [0., np.cos(theta), -np.sin(theta)],
              [0., np.sin(theta), np.cos(theta)]  
              ], dtype = object)
        out = np.zeros(3)
        out[0] = R[0,0]*vector[0] + R[0,1]*vector[1] + R[0,2]*vector[2]
        out[1] = R[1,0]*vector[0] + R[1,1]*vector[1] + R[1,2]*vector[2]
        out[2] = R[2,0]*vector[0] + R[2,1]*vector[1] + R[2,2]*vector[2]
        
    else:
        R = np.array([[[1.]*len(theta), 0., 0.],
              [0., np.cos(theta), -np.sin(theta)],
              [0., np.sin(theta), np.cos(theta)]  
              ], dtype = object)
        out = np.zeros((3,vector.shape[1]))
        out[0] = R[0,0]*vector[0,:] + R[0,1]*vector[1,:] + R[0,2]*vector[2,:]
        out[1] = R[1,0]*vector[0,:] + R[1,1]*vector[1,:] + R[1,2]*vector[2,:]
        out[2] = R[2,0]*vector[0,:] + R[2,1]*vector[1,:] + R[2,2]*vector[2,:]
    return out

def KeplerianToCartesian(sma,ecc,inc,argp,lon,meananom,kep, solvefunc = DanbySolve):
    """ Given a set of Keplerian orbital elements, returns the observable 3-dimensional position, velocity, 
        and acceleration at the specified time.  Accepts and arbitrary number of input orbits.  Semi-major 
        axis must be an astropy unit object in physical distance (ex: au, but not arcsec).  The observation
        time must be converted into mean anomaly before passing into function.
        Inputs:
            sma (1xN arr flt) [au]: semi-major axis in au, must be an astropy units object
            ecc (1xN arr flt) [unitless]: eccentricity
            inc (1xN arr flt) [deg]: inclination
            argp (1xN arr flt) [deg]: argument of periastron
            lon (1xN arr flt) [deg]: longitude of ascending node
            meananom (1xN arr flt) [radians]: mean anomaly 
            kep (1xN arr flt): kepler constant = mu/m where mu = G*m1*m2 and m = [1/m1 + 1/m2]^-1 . 
                        In the limit of m1>>m2, mu = G*m1 and m = m2
        Returns:
            pos (3xN arr) [au]: position in xyz coords in au, with 
                        x = pos[0], y = pos[1], z = pos[2] for each of N orbits
                        +x = +Dec, +y = +RA, +z = towards observer
            vel (3xN arr) [km/s]: velocity in xyz plane.
            acc (3xN arr) [km/s/yr]: acceleration in xyz plane.
        Written by Logan Pearce, 2019, inspired by Sarah Blunt
    """
    import numpy as np
    import astropy.units as u
    
    try:
        sma = sma.to(u.AU)
    except:
        sma = sma*u.AU
    
    # Compute mean motion and eccentric anomaly:
    meanmotion = np.sqrt(kep / sma**3).to(1/u.s)
    try:
        E = solvefunc(EccentricityAnomaly, meananom, ecc, 0.001)
    except:
        nextE = [solvefunc(EccentricityAnomaly, varM,vare, 0.001) for varM,vare in zip(meananom, ecc)]
        E = np.array(nextE)

    # Compute position:
    try:
        pos = np.zeros((3,len(sma)))
    # In the plane of the orbit:
        pos[0,:], pos[1,:] = (sma*(np.cos(E) - ecc)).value, (sma*np.sqrt(1-ecc**2)*np.sin(E)).value
    except:
        pos = np.zeros(3)
        pos[0], pos[1] = (sma*(np.cos(E) - ecc)).value, (sma*np.sqrt(1-ecc**2)*np.sin(E)).value
        
    # Rotate to plane of the sky:
    pos = RotateZ(pos, np.radians(argp))
    pos = RotateX(pos, np.radians(inc))
    pos = RotateZ(pos, np.radians(lon))
    
    # compute velocity:
    try:
        vel = np.zeros((3,len(sma)))
        vel[0], vel[1] = (( -meanmotion * sma * np.sin(E) ) / ( 1 - ecc * np.cos(E) )).to(u.km/u.s).value, \
                (( meanmotion * sma * np.sqrt(1 - ecc**2) *np.cos(E) ) / ( 1 - ecc * np.cos(E) )).to(u.km/u.s).value
    except:
        vel = np.zeros(3)
        vel[0], vel[1] = (( -meanmotion * sma * np.sin(E) ) / ( 1- ecc * np.cos(E) )).to(u.km/u.s).value, \
                (( meanmotion * sma * np.sqrt(1 - ecc**2) *np.cos(E) ) / ( 1 - ecc * np.cos(E) )).to(u.km/u.s).value
    vel = RotateZ(vel, np.radians(argp))
    vel = RotateX(vel, np.radians(inc))
    vel = RotateZ(vel, np.radians(lon))
    
    # Compute accelerations numerically
    # Generate a nearby future time point(s) along the orbit:
    deltat = 0.002*u.yr
    try:
        acc = np.zeros((3,len(sma)))
        futurevel = np.zeros((3,len(sma)))
    except:
        acc = np.zeros(3)
        futurevel = np.zeros(3)
    # Compute new mean anomaly at future time:
    futuremeananom = meananom + meanmotion*((deltat).to(u.s))
    # Compute new eccentricity anomaly at future time:
    try:
        futureE = [solvefunc(EccentricityAnomaly, varM,vare, 0.001) for varM,vare in zip(futuremeananom.value, ecc)]
        futureE = np.array(futureE)
    except:
        futureE = solvefunc(EccentricityAnomaly, futuremeananom.value, ecc, 0.001)
    # Compute new velocity at future time:
    futurevel[0], futurevel[1] = (( -meanmotion * sma * np.sin(futureE) ) / ( 1- ecc * np.cos(futureE) )).to(u.km/u.s).value, \
                (( meanmotion * sma * np.sqrt(1 - ecc**2) *np.cos(futureE) ) / ( 1 - ecc * np.cos(futureE) )).to(u.km/u.s).value
    futurevel = RotateZ(futurevel, np.radians(argp))
    futurevel = RotateX(futurevel, np.radians(inc))
    futurevel = RotateZ(futurevel, np.radians(lon))
    acc = (futurevel-vel)/deltat.value
    
    return np.transpose(pos)*u.au, np.transpose(vel)*(u.km/u.s), np.transpose(acc)*(u.km/u.s/u.yr)

def CartesianToKeplerian(pos, vel, kep):
    """Given observables XYZ position and velocity, compute orbital elements.  Position must be in
       au and velocity in km/s.  Returns astropy unit objects for all orbital elements.
        Args:
            pos (3xN arr) [au]: position in xyz coords in au, with 
                        x = pos[0], y = pos[1], z = pos[2] for each of N orbits
                        +x = +Dec, +y = +RA, +z = towards observer
                        Must be astropy unit array e.g: [1,2,3]*u.AU, ~NOT~ [1*u.AU,2*u.AU,3*u,AU]
            vel (3xN arr) [km/s]: velocity in xyz plane.  Also astropy unit array
            kep (flt) [m^3/s^2] : kepler's constant.  From output of orbittools.keplersconstant. Must be
                        astropy unit object.
        Returns:
            sma (1xN arr flt) [au]: semi-major axis in au, must be an astropy units object
            ecc (1xN arr flt) [unitless]: eccentricity
            inc (1xN arr flt) [deg]: inclination
            argp (1xN arr flt) [deg]: argument of periastron
            lon (1xN arr flt) [deg]: longitude of ascending node
            meananom (1xN arr flt) [radians]: mean anomaly 
        Written by Logan Pearce, 2019, inspired by Sarah Blunt
    """
    import numpy as np
    import astropy.units as u
    # rvector x vvector:
    rcrossv = np.cross(pos, vel)
    # specific angular momentum:
    h = np.sqrt(rcrossv[0]**2 + rcrossv[1]**2 + rcrossv[2]**2)
    # normal vector:
    n = rcrossv / h
    
    # inclination:
    inc = np.arccos(n[2])
    
    # longitude of ascending node:
    lon = np.arctan2(n[0],-n[1])
    
    # semi-major axis:
    r = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
    v = np.sqrt(vel[0]**2 + vel[1]**2 + vel[2]**2)
    sma = 1/((2./r) - ((v)**2/kep))
    
    # ecc and f:
    rdotv = pos[0]*vel[0] + pos[1]*vel[1] + pos[2]*vel[2]
    rdot = rdotv/r
    parameter = h**2 / kep
    ecosf = parameter/r - 1
    esinf = (h)*rdot / (kep.to(u.m**3/u.s**2))
    ecc = np.sqrt(ecosf**2 + esinf**2)
    f = np.arctan2(esinf,ecosf)
    f = f.value%(2.*np.pi)
    
    # E and M:
    E = 2. * np.arctan( np.sqrt( (1 - ecc.value)/ (1 + ecc.value) ) * ( np.tan(f/2.) ) )
    M = E - ecc * np.sin(E)
    
    # argument of periastron:
    rcosu = pos[0] * np.cos(lon) + pos[1] * np.sin(lon)
    rsinu = (-pos[0] * np.sin(lon) + pos[1] * np.cos(lon)) / np.cos(inc)
    uangle = np.arctan2(rsinu,rcosu)
    argp = uangle.value - f
    
    return sma.to(u.au), ecc, np.degrees(inc), (np.degrees(argp)%360.)*u.deg, (np.degrees(lon.value)%360.)*u.deg, M


def GetOrbitTracks(sma,ecc,inc,argp,lon,kep, solvefunc = DanbySolve, Npoints = 100):
    """Compute sky-plane positions along a complete orbit.

    Args:
        sma (astropy.units.Quantity): Semi-major axis.
        ecc (float): Orbital eccentricity.
        inc (float): Inclination in degrees.
        argp (float): Argument of periastron in degrees.
        lon (float): Longitude of ascending node in degrees.
        kep (astropy.units.Quantity): Kepler's constant.
        solvefunc (callable, optional): Eccentric-anomaly solver.
            Defaults to ``DanbySolve``.
        Npoints (int, optional): Number of points along the orbit.
            Defaults to 100.

    Returns:
        tuple of numpy.ndarray: ``(Xs, Ys)`` sky-plane coordinates in the
        units of the input semi-major axis.
    """
    Ms = np.linspace(0,2*np.pi,Npoints)
    Xs = np.zeros(Npoints)
    Ys = np.zeros(Npoints)
    for i in range(Npoints):
        pos, vel, acc = KeplerianToCartesian(sma,ecc,inc,argp,lon,Ms[i],kep, solvefunc = solvefunc)
        Xs[i] = pos[0].value
        Ys[i] = pos[1].value
    return Xs, Ys

def DrawSepAndPA(Nsamples, Mstar1, Mstar2, SMALogLowerBound = 0, SMALogUpperBound = 3,
                EccNielsenPrior = True, DrawLON = True, 
                DrawSMA = True, solvefunc = DanbySolve, FixedSMA =100*u.AU):
    ''' Generate a set of Nsamples simulated companions and return their current separation \
        and position angle in the plane of the sky.

    Args:
        Nsamples (int): number of simulated companions to generate
        Mstar1 (astropy units object): Mass of primary
        Mstar2 (astropy units object): Mass of simulated companion
        EccNielsenPrior (bool): If true, draw eccentricity from a linearly descending prior given in Nielsen+ 2019,
            if false draw from uniform prior on [0,1].  Default = True
        DrawLON (bool): If true, draw longitude of nodes from Unif[0,360] deg.  If false all LON values will be zero.
            Default = True
        DrawSMA (bool): If true, draw semi-major axis from log linear prior.  if false all SMA will be 100 AU. Default = True
        SMALogLowerBound, SMALogUpperBound (flt): draw semi-major axis from log linear prior between these
            two bounds.  Default = 0,3
        solvefunc (function): Function to use for solving for eccentricity anomaly.  Default = DanbySolve
        FixedSMA (astropy unit object): If DrawSMA = False, supply a value of SMA as an astropy unit object

    Returns:
        arr: separations in AU
        arr: position angles in degrees east of north

    '''
    from projecc import DrawOrbits, DanbySolve, KeplerianToCartesian
    import numpy as np

    kep = KeplersConstant(Mstar1,Mstar2)

    sma, ecc, inc, argp, lon, meananom = DrawOrbits(Nsamples, EccNielsenPrior = EccNielsenPrior, DrawLON = DrawLON, 
            DrawSMA = DrawSMA, SMALowerBound = SMALogLowerBound, SMAUpperBound = SMALogUpperBound, FixedSMA = FixedSMA)

    pos, vel, acc = KeplerianToCartesian(sma,ecc,inc,argp,lon,meananom,kep, solvefunc = solvefunc)
    r = np.sqrt(pos[:,0]**2 + pos[:,1]**2).value
    phi = ((np.degrees(np.arctan2(pos[:,1].value,pos[:,0].value))) ) % 360

    return r, phi

def GetSepAndPA(pos):
    """Calculate projected separation and position angle from Cartesian positions.

    Args:
        pos (astropy.units.Quantity): Cartesian position samples from
            ``KeplerianToCartesian``.

    Returns:
        tuple of numpy.ndarray: Projected separations and position angles in
        degrees east of north.
    """
    r = np.sqrt(pos[:,0]**2 + pos[:,1]**2).value
    dec = pos[:,0]
    ra = pos[:,1]
    phi = (np.arctan2(ra,dec).to(u.deg).value)%360
    return r, phi

def MonteCarloIt(thing, N = 10000):
    ''' 
    Generate a random sample of size = N from a 
    Gaussian centered at thing[0] with std thing[1]
    
    Args:
        thing (tuple, flt): tuple of (value,uncertainty).  Can be either astropy units object \
            or float
        N (int): number of samples
    Returns:
        array: N random samples from a Gaussian.

    Written by Logan Pearce, 2020
    '''
    try:
        out = np.random.normal(thing[0].value,thing[1].value,N)
    except:
        out = np.random.normal(thing[0],thing[1],N)

    return out


def _draw_truncated_normal(thing, Ntrials, bounds=(0.0, 1.0)):
    """Draw Gaussian samples conditioned to lie within a half-open interval."""
    try:
        mean, sigma = thing[0].value, thing[1].value
    except AttributeError:
        mean, sigma = thing
    mean, sigma = float(mean), float(sigma)
    lower, upper = bounds

    if not np.isfinite(mean) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Gaussian mean and standard deviation must be finite, "
            "with nonnegative standard deviation."
        )
    if sigma == 0:
        if lower <= mean < upper:
            return np.full(Ntrials, mean)
        raise ValueError(f"Fixed value {mean} is outside [{lower}, {upper}).")

    from scipy.stats import truncnorm

    upper = np.nextafter(upper, lower)
    a = (lower - mean) / sigma
    b = (upper - mean) / sigma
    return truncnorm.rvs(a, b, loc=mean, scale=sigma, size=Ntrials)


def GetPhaseAngle(MeanAnom, ecc, inc, argp):
    ''' Function for returning observed phase angle given orbital elements
    Args:
        MeanAnom (flt): Mean anomly in radians, where MeanAnom = orbit fraction*2pi, or M=2pi * time/Period
        ecc (flt): eccentricity, defined on [0,1)
        inc (flt): inclination in degrees, where inc = 90 is edge on, inc = 0 or 180 is face on orbit
        argp (flt): argument of periastron in degrees, defined on [0,360)
        
    Returns:
        flt: phase angle in degrees
    Written by Logan Pearce, 2023
    '''
    import numpy as np
    inc = np.radians(inc)
    argp = np.radians(argp)
    EccAnom = DanbySolve(EccentricityAnomaly, MeanAnom, ecc, 0.001, maxnum=50)
    TrueAnom = 2*np.arctan( np.sqrt( (1+ecc)/(1-ecc) ) * np.tan(EccAnom/2) )
    Alpha = np.arccos( np.sin(inc) * np.sin(TrueAnom + argp) )
    
    return np.degrees(Alpha)

def GetPhasesFromOrbit(sma,ecc,inc,argp,lon,Ms,Mp):
    ''' Creates an array of viewing phases for an orbit in the plane of the sky to the observer with the maximum phase
     (faintest contrast) at inferior conjunction (where planet is aligned between star and observer) and minimum phase 
     (brightest) at superior conjunction.

    Args:
        sma [flt]: semi-major axis in au 
        ecc [flt]: eccentricity
        inc [flt]: inclination in degrees
        argp [flt]: argument of periastron in degrees
        lon [flt]: longitude of ascending node in degrees
        Ms [flt]: star mass in solar masses
        Mp [flt]: planet mass in Jupiter masses

    Returns:
        tuple: ``(x, y, z, phases)`` arrays along the orbit. Positions are in
        astronomical units, and viewing phases are in degrees.

    '''
    # Getting phases for the orbit described by the mean orbital params:
    import astropy.units as u
    # Find the above functions here: https://github.com/logan-pearce/myastrotools/blob/2bbc284ab723d02b7a7189494fd3eabaed434ce1/myastrotools/tools.py#L2593
    # and here: https://github.com/logan-pearce/myastrotools/blob/2bbc284ab723d02b7a7189494fd3eabaed434ce1/myastrotools/tools.py#L239
    # Make lists to hold results:
    xskyplane,yskyplane,zskyplane = [],[],[]
    phase = []
    # How many points to compute:
    Npoints = 1000
    # Make an array of mean anomaly:
    meananom = np.linspace(0,2*np.pi,Npoints)
    # Compute kepler's constant:
    kepmain = KeplersConstant(Ms*u.Msun, Mp*u.Mjup)
    # For each orbit point:
    for m in meananom:
        # compute 3d projected position:
        pos, vel, acc = KeplerianToCartesian(sma*u.au,ecc,inc,argp,lon,m,kepmain)
        # add to list:
        xskyplane.append(pos[0].value)
        yskyplane.append(pos[1].value)
        zskyplane.append(pos[2].value)

    ##### Getting the phases as a function of mean anom: ###########
    ###### Loc of inf conj:
    # Find all points with positive z -> out of sky plane:
    towardsobsvers = np.where(np.array(zskyplane) > 0)[0]
    # mask everything else:
    maskarray = np.ones(Npoints) * 99999
    maskarray[towardsobsvers] = 1
    # mask x position:
    xtowardsobsvers = np.array(xskyplane)*maskarray
    # find where x position is minimized in the section of orbit towards the observer:
    infconj_ind = np.where( np.abs(xtowardsobsvers) == min(np.abs(xtowardsobsvers)) )[0][0]
    ###### Loc of sup conj:
    # Do the opposite - find where x in minimized for points into the plane/away from observer
    awayobsvers = np.where(np.array(zskyplane) < 0)[0]
    maskarray = np.ones(Npoints) * 99999
    maskarray[awayobsvers] = 1
    xawayobsvers = np.array(xskyplane)*maskarray
    supconj_ind = np.where( np.abs(xawayobsvers) == min(np.abs(xawayobsvers)) )[0][0]

    #### Find max and min value phases for this inclination:
    phis = np.linspace(0,180,Npoints)
    phases = np.array(alphas(inc,phis))
    minphase = min(phases)
    maxphase = max(phases)
    # Generate empty phases array:
    phases_array = np.ones(Npoints)

    ###### Set each side of the phases array to range from min to max phase on either side of 
    # inf/sup conjunctions:
    if supconj_ind > infconj_ind:
        # Set one side of the phases array to phases from max to min
        phases_array[0:len(xskyplane[infconj_ind:supconj_ind])] = np.linspace(maxphase,minphase,
                                                            len(xskyplane[infconj_ind:supconj_ind]))
        # # Set the other side to phases from min to max
        phases_array[len(xskyplane[infconj_ind:supconj_ind]):] = np.linspace(minphase,maxphase,
                                                            len(xskyplane)-len(xskyplane[infconj_ind:supconj_ind]))
        # Finally roll the array to align with the mean anomaly array:
        phases_array = np.roll(phases_array,infconj_ind)


    else:
        # Set one side of the phases array to phases from min to max
        phases_array[0:len(xskyplane[supconj_ind:infconj_ind])] = np.linspace(minphase,maxphase,
                                                            len(xskyplane[supconj_ind:infconj_ind]))
        # # Set the other side to phases from max to min
        phases_array[len(xskyplane[supconj_ind:infconj_ind]):] = np.linspace(maxphase,minphase,
                                                            len(xskyplane)-len(xskyplane[supconj_ind:infconj_ind]))
        # Finally roll the array to align with the mean anomaly array:
        phases_array = np.roll(phases_array,supconj_ind)

    return xskyplane, yskyplane, zskyplane, phases_array


def GetKDE(ra, dec, size=100j):
    """Evaluate a two-dimensional kernel density estimate.

    Args:
        ra (array-like): Right ascension samples.
        dec (array-like): Declination samples, with the same length as ``ra``.
        size (complex, optional): Grid resolution passed to ``numpy.mgrid``.
            Defaults to ``100j``.

    Returns:
        tuple: A tuple containing the transposed density grid and its
        ``xmin``, ``ymin``, ``xmax``, and ``ymax`` bounds.
    """
    from scipy import stats
    xmin = ra.min()
    xmax = ra.max()
    ymin = dec.min()
    ymax = dec.max()
    X, Y = np.mgrid[xmin:xmax:size, ymin:ymax:size]
    positions = np.vstack([X.ravel(), Y.ravel()])
    values = np.vstack([ra,dec])
    kernel = stats.gaussian_kde(values)
    Z = np.reshape(kernel(positions).T, X.shape)

    return Z.T, xmin, ymin, xmax, ymax

def GetCLevels(arr, sigmas = [1,2,3]):
    """Calculate histogram thresholds for Gaussian confidence contours.

    Args:
        arr (numpy.ndarray): Two-dimensional histogram or density array.
        sigmas (sequence of float, optional): Gaussian sigma levels to
            convert to enclosed probability thresholds. Defaults to
            ``[1, 2, 3]``.

    Returns:
        numpy.ndarray: Sorted density thresholds corresponding to ``sigmas``.
    """
    Hflat = arr.flatten()
    inds = np.argsort(Hflat)[::-1]
    Hflat = Hflat[inds]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]

    levels = 1.0 - np.exp(-0.5 * np.array(sigmas) ** 2)
    V = np.empty(len(levels))
    for i, v0 in enumerate(levels):
        try:
            V[i] = Hflat[sm <= v0][-1]
        except IndexError:
            V[i] = Hflat[0]
    clevels = np.sort(V)
    return clevels

from scipy.ndimage import gaussian_filter
def GetHist(xx,yy, sigmas = [1,2]):
    """Generate a two-dimensional histogram and contour levels.

    Args:
        xx (array-like): Samples along the first coordinate.
        yy (array-like): Samples along the second coordinate.
        sigmas (sequence of float, optional): Gaussian sigma levels for
            contour thresholds. Defaults to ``[1, 2]``.

    Returns:
        tuple: Histogram counts, x and y bin edges, bin midpoints, and sorted
        contour thresholds.
    """
    H, xe,ye = np.histogram2d(xx, yy, bins=(100,100))
    Hflat = H.flatten()
    inds = np.argsort(Hflat)[::-1]
    Hflat = Hflat[inds]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]
    
    levels = 1.0 - np.exp(-0.5 * np.array(sigmas) ** 2)
    V = np.empty(len(levels))
    for i, v0 in enumerate(levels):
        try:
            V[i] = Hflat[sm <= v0][-1]
        except IndexError:
            V[i] = Hflat[0]
    midpoints = (xe[1:] + xe[:-1])/2, (ye[1:] + ye[:-1])/2
    return H, xe, ye, midpoints, np.sort(V)

def alphas(inc, phis):
    '''
    From Lovis+ 2017 sec 2.1:<br>
    $\\cos(\\alpha) = - \\sin(i) \\cos(\\phi)$<br>
    where $i$ is inclination and $\\phi$ is orbital phase with $\\phi= 0$ at inferior conjunction

    args:
        inc [flt]: inclination in degrees
        phis [arr]: array of phi values from zero to 360 in degrees

    Returns:
        list of float: Viewing phase angles in degrees along the orbit.
    '''
    alphs = []
    for phi in phis:
        alphs.append(np.degrees(np.arccos(-np.sin(np.radians(inc)) * np.cos(np.radians(phi)))))
    return alphs


def GetOrbitPlaneOfSky(sma,ecc,inc,argp,lon,meananom,kep):
    ''' For a value fo sma, ecc, inc, argp, lan, and mass, compute the position in the sky plane for one or
    an array of mean anomaly values past periastron.

    args:
        sma [astropy unit object]: semi-major axis in au
        ecc [flt]: eccentricity
        inc [flt]: inclination in degrees
        argp [flt]: argument of periastron in degrees
        lon [flt]: longitude of nodes in degrees
        meananom [flt or arr]: a single value or array of values for the mean anomaly in radians at which 
            to compute positions
        kep [astropy unit object]: value of Kepler's constant for the system
    
    Returns:
        flt or arr: X value of position, where +x corresponds to +Declination
        flt or arr: Y value, where +Y corresponds to +Right Ascension
        flt or arr: Z value, where +Z corresponds to towards the observer
    '''
    try:
        X,Y,Z = [],[],[]
        for m in meananom:
            pos, vel, acc = KeplerianToCartesian(sma,ecc,inc,argp,lon,m,kep)
            X.append(pos[0].value)
            Y.append(pos[1].value)
            Z.append(pos[2].value)
    except TypeError:
        X = pos[0].value
        Y = pos[1].value
        Z = pos[2].value
    return X, Y, Z

def GetOrbitPlaneOfOrbit(sma,ecc,meananom):
    ''' For a value fo sma, ecc, and mass, compute the position in the orbit plane for one or
    an array of mean anomaly values past periastron.

    args:
        sma [astropy unit object]: semi-major axis in au
        ecc [flt]: eccentricity
        meananom [flt or arr]: a single value or array of values for the mean anomaly in radians at which 
            to compute positions
        kep [astropy unit object]: value of Kepler's constant for the system
    
    Returns:
        flt or arr: x value of position, where +x corresponds to semi-major axis towards periastron
        flt or arr: y value, where +y corresponds to semi-minor axis counterclockwise perpendiculat to +x
        flt or arr: z value, where +z corresponds to angular momentum vector for right handed system
    '''
    import numpy as np
    import astropy.units as u
    try:
        x,y,z = [],[],[]
        for m in meananom:
            E = DanbySolve(EccentricityAnomaly, m, ecc, 0.001)
            x.append((sma*(np.cos(E) - ecc)).value)
            y.append((sma*np.sqrt(1-ecc**2)*np.sin(E)).value)
            z.append(0)
    except TypeError:
        E = DanbySolve(EccentricityAnomaly, meananom, ecc, 0.001)
        x = (sma*(np.cos(E) - ecc)).value
        y = (sma*np.sqrt(1-ecc**2)*np.sin(E)).value
        z = 0
        
    return x,y,z

def GetOrbitPlaneOfOrbit_at_single_moment(sma,ecc,meananom):
    """Compute orbital-plane positions at one or more mean anomalies.

    Inputs may be scalars or broadcast-compatible arrays. The eccentric
    anomaly is solved independently for each set of orbital parameters.

    Args:
        sma (astropy.units.Quantity or array-like): Semi-major axis. Quantity
            units, if provided, are preserved in the returned coordinates.
        ecc (float or array-like): Orbital eccentricity.
        meananom (float or array-like): Mean anomaly in radians.

    Returns:
        tuple: ``(x, y)`` positions in the orbital plane. Each result has the
        broadcast shape of the inputs.
    """
    import numpy as np
    import astropy.units as u

    sma_unit = sma.unit if isinstance(sma, u.Quantity) else None
    sma_values = sma.value if isinstance(sma, u.Quantity) else sma
    sma_values, ecc_values, meananom_values = np.broadcast_arrays(
        np.asarray(sma_values, dtype=float),
        np.asarray(ecc, dtype=float),
        np.asarray(meananom, dtype=float),
    )

    eccentric_anomaly =  DanbySolve(
        EccentricityAnomaly, meananom_values, ecc_values, 0.001
    )

    x = sma_values * (np.cos(eccentric_anomaly) - ecc_values)
    y = sma_values * np.sqrt(1 - ecc_values**2) * np.sin(eccentric_anomaly)
    if sma_unit is not None:
        x = x * sma_unit
        y = y * sma_unit

    return x,y

def PlanetMass2Radius(M):
    """Estimate a planet or brown dwarf's radius from its mass.

    Uses the theoretical mass-radius relation published in Pearce et al. 2025.

    Args:
        M (float, array-like, or astropy.units.Quantity): One or more
            nonnegative masses in Earth masses. Quantities are converted to
            Earth masses before applying the relation.

    Returns:
        float or numpy.ndarray: Estimated radius or radii in Earth radii.
            Scalar inputs return a float; array inputs preserve their shape.

    Raises:
        ValueError: If any mass is negative or non-finite.

    References:
        https://jaredmales.github.io/mxlib-doc/group__planets.html#ga4b350ecfdeaca1bedb897db770b09789
    """
    if isinstance(M, u.Quantity):
        M = M.to_value(u.Mearth)

    masses = np.asarray(M, dtype=float)
    scalar_input = masses.ndim == 0
    masses = np.atleast_1d(masses)
    if not np.isfinite(masses).all():
        raise ValueError("Mass values must be finite.")
    if np.any(masses < 0):
        raise ValueError("Mass values must be nonnegative.")

    radii = np.empty(masses.shape, dtype=float)

    mask = masses < 4.1
    radii[mask] = masses[mask] ** (1 / 3)

    mask = (masses >= 4.1) & (masses < 15.84)
    radii[mask] = 0.62 * masses[mask] ** 0.67

    mask = (masses >= 15.84) & (masses < 3591.1)
    log_mass = np.log10(masses[mask])
    coefficients = [14.0211, -44.8414, 53.6554, -25.3289, 5.4920, -0.4586]
    polynomial = np.zeros_like(log_mass)
    for power, coefficient in enumerate(coefficients):
        polynomial += coefficient * log_mass**power
    radii[mask] = polynomial

    mask = masses >= 3591.1
    radii[mask] = 32.03 * masses[mask] ** (-1 / 8)

    if scalar_input:
        return float(radii[0])
    return radii

def ComputeTeq(StarTeff, StarRad, sep, Ab = 0.3, fprime = 1/4):
    ''' Compute average equilibrium temperature from flux balance, from Seager 2016 Exoplanet Atmospheres eqn 3.9
    https://books.google.com/books?id=XpaYJD7IE20C

    Args:
        StarTeff [flt]: star effective temperature
        StarRad [astropy unit object]: star radius
        sep [astropy unit object]: star-planet orbit plane separation in distance units
        Ab [flt]: Albedo. Default = 0.3
        fprime [flt]: Default = 1/4
    Returns:
        float or numpy.ndarray: Average equilibrium temperature in kelvin.
    '''
    import astropy.units as u
    StarRad = StarRad.to(u.km)
    sep = sep.to(u.km)
    return (StarTeff * np.sqrt(StarRad/sep) * ((fprime * (1 - Ab))**(1/4))).value

def MakeTrialArray(input, Ntrials = 1000):
    """Draw samples from a Gaussian pair or an empirical sample distribution.

    Lists and tuples are interpreted as ``(mean, standard deviation)``;
    other array-like inputs are treated as samples for a kernel density
    estimate. Constant sample inputs produce repeated constant values.

    Args:
        input (sequence or array-like): Gaussian parameters or prior samples.
        Ntrials (int, optional): Number of values to draw. Defaults to 1000.

    Returns:
        numpy.ndarray: The requested random samples.
    """
    if isinstance(input, (list, tuple)):
        out = MonteCarloIt(input, Ntrials)
    else:
        out = _draw_from_kde(input, Ntrials)
    return out

def RadToDeg(thing):
    """Convert radian values to degrees.

    Args:
        thing (float, list, tuple, or numpy.ndarray): Angle value or values
            in radians.

    Returns:
        float, list, tuple, or numpy.ndarray: Converted values. If any input
        value is NaN, the original input is returned unchanged.
    """
    if np.isnan(thing).any():
        pass
    else:
        # Preserve sequence type for Gaussian parameters.
        if isinstance(thing, tuple):
            thing = tuple(i*u.rad.to(u.deg) for i in thing)
        elif isinstance(thing, list):
            thing = [i*u.rad.to(u.deg) for i in thing]
        # if array or float just do it
        else:
            thing = thing*u.rad.to(u.deg)
    return thing


from astropy.time import Time


def _orbit_time_scale(scale):
    # UTC and UT1 are not uniform dynamical time scales. Convert their
    # instants, rather than reinterpreting the input coordinates as TDB.
    return "tdb" if scale in ("utc", "ut1") else scale


class Planet(object):
    ''' Class for simulating orbits in the plane of the sky at a specific time given orbital parameters with gaussian errors.
    Parameters may be supplied as tuples of [mean,std] or array-like samples.
    Non-list/tuple array-like inputs, including pandas Series, are converted to NumPy arrays.
    
    Args:
        sma [tuple or arr]: semi-major axis in au
        ecc [tuple or arr]: eccentricity
        argp [tuple or arr]: argument of periastron of planet in degrees
        lan [tuple or arr or nan]: longitude of ascending node in degrees
        period [tuple or arr]: period in days
        Mp [tuple or arr]: planet minimum mass in Earth masses
        Mstar [tuple or arr]: star mass in solar masses
        parallax [tuple or arr]: system distance in parsec
        Mp_is_Mpsini [bool]: Set to True if the planet mass is an Msin(i) value, Default: False
        mass_unit [astropy unit]: unit of planet mass. Default: u.Mearth
        period unit [astropy unit]: unit of period. Default: u.d
        sma_unit [astropy unit]: unit of semi-major axis. Default: u.au
        t0_unit [str]: unit of periastron passage, must be acceptable to astropy.time.Time, like 'jd', 'mjd', or 'decimalyear'. Defaut: 'jd'
        angle_units [str]: unit of inc, argp, and lan, either 'rad' or 'deg'. Default: 'deg'
        parallax_units [astropy unit]: unit of parallax. Default: u.mas
    '''
    def __init__(self, sma, ecc, inc, argp, lan, period, t0, Mp, Mstar, parallax,
                 Mp_is_Mpsini = False,
                 mass_unit = u.Mearth, period_unit = u.d, sma_unit = u.au, t0_unit = 'jd',
                 angle_units = 'deg', parallax_unit = u.mas, t0_scale='utc'):
        """Initialize orbital parameters and calculate maximum elongation.

        Tuple parameters are interpreted as ``(mean, standard deviation)``.
        Non-list/tuple array-like parameters are interpreted as samples.
        Numeric epochs use ``t0_unit`` and ``t0_scale``. An Astropy Time
        retains its own scale. ``t0`` remains available in decimal years
        for display, but propagation uses the original Time epochs.

        Args:
            sma (tuple or array-like): Semi-major axis values in ``sma_unit``.
            ecc (tuple or array-like): Eccentricity values.
            inc (float, tuple, or array-like): Inclination values in
                ``angle_units``; NaN requests an inclination prior.
            argp (tuple or array-like): Argument of periastron in
                ``angle_units``.
            lan (float, tuple, or array-like): Longitude of ascending
                node in ``angle_units``; NaN requests a longitude prior.
            period (tuple or array-like): Orbital period in ``period_unit``.
            t0 (Time or numeric inputs): Periastron epochs. A numeric pair
                (list or tuple) gives the epoch and its standard deviation
                in the units of ``t0_unit``; a NumPy array contains samples.
            Mp (tuple or array-like): Planet mass, or minimum mass when
                ``Mp_is_Mpsini`` is True, in ``mass_unit``.
            Mstar (tuple or array-like): Stellar mass in solar masses.
            parallax (tuple or array-like): Parallax in ``parallax_unit``.
            Mp_is_Mpsini (bool, optional): Whether ``Mp`` is a minimum mass.
                Defaults to False.
            mass_unit (astropy.units.Unit, optional): Unit for ``Mp``.
                Defaults to ``u.Mearth``.
            period_unit (astropy.units.Unit, optional): Unit for ``period``.
                Defaults to ``u.d``.
            sma_unit (astropy.units.Unit, optional): Unit for ``sma``.
                Defaults to ``u.au``.
            t0_unit (str, optional): Astropy time format for ``t0``.
                Defaults to ``"jd"``.
            angle_units (str, optional): Unit for angular inputs, either
                ``"rad"`` or ``"deg"``. Defaults to ``"deg"``.
            parallax_unit (astropy.units.Unit, optional): Unit for
                ``parallax``. Defaults to ``u.mas``.
            t0_scale (str, optional): Scale of numeric periastron epochs
                and numeric observation dates. Defaults to UTC for
                compatibility; use "tdb" for a fit reported in TDB.

        Returns:
            None.
        """
        inputs = (sma, ecc, inc, argp, lan, period, t0, Mp, Mstar, parallax)
        inputs = tuple(
            value if isinstance(value, (list, tuple, Time)) or np.isscalar(value)
            else np.asarray(value)
            for value in inputs
        )
        sma, ecc, inc, argp, lan, period, t0, Mp, Mstar, parallax = inputs
        self.sma = sma
        self.sma_unit = sma_unit
        self.ecc = ecc
        self.inc = inc
        self.argp = argp
        self.lan = lan
        self.angle_units = angle_units
        if self.angle_units == 'rad':
            self.inc = RadToDeg(self.inc)
            self.argp = RadToDeg(self.argp)
            self.lan = RadToDeg(self.lan)
            self.angle_units = 'deg'
        self.period = period
        self.period_unit = period_unit
        self._t0_sigma = None
        if isinstance(t0, Time):
            self.t0_epoch = t0.copy()
            self.t0 = t0.decimalyear
        elif isinstance(t0, (list, tuple)) and len(t0) == 2:
            self.t0_epoch = Time(t0[0], format=t0_unit, scale=t0_scale)
            unit = u.d if t0_unit in ("jd", "mjd") else u.yr
            self._t0_sigma = t0[1] * unit
            self.t0 = [self.t0_epoch.decimalyear, self._t0_sigma.to_value(u.yr)]
        else:
            self.t0_epoch = Time(t0, format=t0_unit, scale=t0_scale)
            self.t0 = self.t0_epoch.decimalyear
        self.t0_scale = self.t0_epoch.scale
        self.t0_unit = 'decimalyear'
        self.Mp_is_Mpsini = Mp_is_Mpsini
        if Mp_is_Mpsini:
            self.Mpsini = Mp
            self.Mp = np.nan
        else:
            self.Mp = Mp
            self.Mpsini = np.nan
        self.mass_unit = mass_unit
        self.Mstar = Mstar
        self.parallax_unit = parallax_unit
        self.parallax = np.asarray(parallax)*parallax_unit.to(u.mas)
        if type(self.sma) == tuple:
            distance = 1000/(MonteCarloIt(self.parallax))
            self.distance = [np.mean(distance),np.std(distance)]
        else:
            self.distance = 1000/self.parallax
        self.GetDateOfMaxElongation()


    def _sample_periastron(self, Ntrials):
        # Sample elapsed days from a nearby reference, not fractions of
        # calendar years (whose lengths differ).
        epochs = getattr(self.t0_epoch, _orbit_time_scale(self.t0_scale))
        if self._t0_sigma is not None:
            offsets = MonteCarloIt([0.0, self._t0_sigma.to_value(u.d)], Ntrials)
            return epochs + offsets * u.d
        ref = epochs if epochs.isscalar else epochs[0]
        offsets = (epochs - ref).to_value(u.d)
        return ref + _draw_from_kde(offsets, Ntrials) * u.d

    def GetDateOfMaxElongation(self, nearest_to = None):
        '''
        Find the date of maximum elongation for the planet given the orbital parameters 
        and a date to compute around.
        If no date is supplied, it will compute the next date of maximum elongation after
        the current date.

        Args:
            nearest_to [astropy Time object]: date around which to compute the date of maximum elongation.  
                    If None, will compute around the current date.  

        Returns:
            numpy.ndarray or None: Simulated maximum-elongation dates when
            ``nearest_to`` is provided; otherwise, None.
        '''
        if nearest_to is None:
            date = Time.now()
        elif isinstance(nearest_to, Time):
            date = nearest_to
        else:
            date = Time(nearest_to, format="decimalyear", scale=self.t0_scale)

        self.obstime = getattr(date, self.t0_scale).decimalyear
        periarray = self._sample_periastron(1000)
        date = getattr(date, periarray.scale)
        periodarray = MakeTrialArray(self.period, Ntrials=1000) * self.period_unit
        cycles = np.ceil((date - periarray).to_value(u.d) / periodarray.to_value(u.d))
        nearest_peri = periarray + cycles * periodarray
        self.nearest_peri = getattr(nearest_peri, self.t0_scale).decimalyear

        # Using the mean orbit parameter values generate an array of 
        # separations spanning one orbit:
        Orbfrac = np.linspace(0,1,1000)

        if type(self.sma) == tuple:
            self.mean_sma = self.sma[0]
            self.mean_ecc = self.ecc[0]
            self.mean_argp = self.argp[0]
            self.mean_period = self.period[0]
            self.mean_Mstar = self.Mstar[0]
            self.mean_distance = self.distance[0]
            if self.Mp_is_Mpsini:
                self.mean_Mp = self.Mpsini[0]
            else:
                self.mean_Mp = self.Mp[0]
            self.mean_lan = 0 #lan doesn't matter for separation, so just set to zero
        else:
            self.mean_sma = np.mean(self.sma)
            self.mean_ecc = np.mean(self.ecc)
            self.mean_argp = np.mean(self.argp)
            self.mean_period = np.mean(self.period)
            self.mean_Mstar = np.mean(self.Mstar)
            self.mean_distance = np.mean(self.distance)
            if self.Mp_is_Mpsini:
                self.mean_Mp = np.mean(self.Mpsini)
            else:
                self.mean_Mp = np.mean(self.Mp)
            self.mean_lan = 0 #lan doesn't matter for separation, so just set to zero
        if type(self.inc) == tuple:
            self.mean_inc = self.inc[0]
        elif type(self.inc) == int:
            self.mean_inc = self.inc
        else:
            self.mean_inc = np.mean(self.inc)
        if np.isnan(self.inc).any():
            self.mean_inc = 60

        if self.Mp_is_Mpsini:
            self.mean_Mp = self.mean_Mpsini / np.sin(np.radians(self.mean_inc))

        # create empty container:
        seps1 = []
        # Compute kepler's constant
        kep = KeplersConstant(self.Mstar[0]*u.Msun, self.mean_Mp*self.mass_unit)
        ras1, decs1 = [], []
        for i in range(len(Orbfrac)):
            pos, vel, acc = KeplerianToCartesian(self.mean_sma*self.sma_unit.to(u.au),
                                                    self.mean_ecc,
                                                    self.mean_inc,
                                                    self.mean_argp,
                                                    self.mean_lan,
                                                    Orbfrac[i]*2*np.pi,kep, 
                                                    solvefunc = DanbySolve)
            decs1.append((pos[0].value / self.mean_distance)*1000)
            ras1.append((pos[1].value / self.mean_distance)*1000)
            seps1.append((np.sqrt(pos[0].value**2 + pos[1].value**2)/ self.mean_distance)*1000)
        self.ras_mean_params = ras1
        self.decs_mean_params = decs1
        self.seps_mean_params = seps1
        
        # Find where its at largest separation:
        self.ind_of_max_elongation = np.where(seps1 == max(seps1))[0]
        # Apply the elapsed interval in the same coordinate time scale.
        interval = Orbfrac[self.ind_of_max_elongation] * self.mean_period * self.period_unit
        self.time_of_max_elongation_days = interval.to_value(u.d)
        max_elongation = nearest_peri + interval
        self.date_of_max_elongation = np.median(
            getattr(max_elongation, self.t0_scale).decimalyear
        )
        if nearest_to is not None:
            return self.date_of_max_elongation


def KDEPrior(array, num_samples=1000):
    '''
    Given an array of values, compute a kernel density estimate of the distribution. 
    Then draw num_samples from that distribution. 
    Returns the KDE object, the x values, and the density values.

    Args:
        array (array-like): Input array of values to estimate the density from.
        num_samples (int): Number of samples to draw from the KDE. Default is 1000.
    
    Returns:
        kde (scipy.stats.gaussian_kde): The KDE object.
        x (numpy.ndarray): The x values over which the density is evaluated.
        density (numpy.ndarray): The estimated density values corresponding to x.

    '''
    from scipy.stats import gaussian_kde
    samples = np.asarray(array)
    samples = samples[np.isfinite(samples)]
    
    kde = gaussian_kde(samples)
    x = np.linspace(samples.min(), samples.max(), num_samples)
    density = kde(x)

    return kde, x, density

def _draw_from_kde(array, Ntrials, bounds=None):
    """Draw from a one-dimensional sample distribution.

    Constant finite samples are repeated directly because a KDE cannot be
    constructed from a singular covariance matrix. Optional bounds condition
    KDE draws on a half-open interval.

    Args:
        array (array-like): One-dimensional numeric samples.
        Ntrials (int): Number of values to draw.
        bounds (tuple, optional): Inclusive lower and exclusive upper bounds.

    Returns:
        numpy.ndarray: Random draws, or repeated values for constant input.

    Raises:
        ValueError: If the input is not one-dimensional or contains no finite
            values, or too few bounded values can be drawn.
    """
    samples = np.asarray(array)
    if samples.ndim == 0:
        samples = samples.reshape(1)
    if samples.ndim != 1:
        raise ValueError("KDE samples must be one-dimensional.")
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        raise ValueError("Cannot sample a KDE with no finite input values.")
    if bounds is not None:
        lower, upper = bounds
        if not lower < upper:
            raise ValueError("KDE lower bound must be less than its upper bound.")
    if samples.size == 1 or np.all(samples == samples[0]):
        if bounds is not None and not lower <= samples[0] < upper:
            raise ValueError(
                f"Constant KDE input {samples[0]} is outside [{lower}, {upper})."
            )
        return np.full(Ntrials, samples[0])
    kde = KDEPrior(samples, num_samples=Ntrials)[0]
    if bounds is None:
        return kde.resample(Ntrials)[0]

    draws = np.empty(Ntrials)
    filled = 0
    attempts = 0
    max_attempts = max(10_000, Ntrials * 100)
    while filled < Ntrials and attempts < max_attempts:
        batch_size = min(max(2 * (Ntrials - filled), 128), max_attempts - attempts)
        candidates = kde.resample(batch_size)[0]
        valid = candidates[(candidates >= lower) & (candidates < upper)]
        count = min(valid.size, Ntrials - filled)
        draws[filled:filled + count] = valid[:count]
        filled += count
        attempts += batch_size

    if filled < Ntrials:
        raise ValueError(
            f"Could not draw {Ntrials} KDE samples within [{lower}, {upper})."
        )
    return draws

class OrbitDraws:
    """Aligned orbital draws, one complete orbit per row.

    Use this explicitly for correlated fitted samples. Supply matching
    one-dimensional columns (scalars broadcast): ``sma`` in AU, ``inc``,
    ``argp`` and ``lan`` in degrees, ``Mstar`` in solar masses, true
    ``Mp`` in Earth masses, and ``distance`` in parsecs. ``period``
    accepts a time Quantity or numeric years. ``t_peri`` is an Astropy
    Time in the fit's time scale; it must be a periastron epoch, not
    a transit epoch. Optional ``planet_radius`` is in Earth radii or a
    length Quantity, and is kept paired with the other columns.
    Numeric observation dates use ``date_scale`` (defaults to the
    scale of ``t_peri``); explicit Time inputs retain their instants.
    """

    _columns = ("sma", "ecc", "inc", "argp", "lan", "period", "Mstar",
                "Mp", "distance", "planet_radius", "Mpsini")

    def __init__(self, *, sma, ecc, inc, argp, lan, period, t_peri, Mstar,
                 Mp, distance, planet_radius=None, Mpsini=None, prior="joint",
                 date_scale=None):
        if not isinstance(t_peri, Time) or t_peri.ndim > 1:
            raise ValueError("t_peri must be a scalar or one-dimensional astropy Time.")
        if isinstance(period, u.Quantity):
            period = period.to_value(u.yr)
        if isinstance(planet_radius, u.Quantity):
            planet_radius = planet_radius.to_value(u.R_earth)
        values = locals()
        columns = {
            name: np.asarray(values[name], dtype=float)
            for name in self._columns if values[name] is not None
        }
        n = max([t_peri.size] + [v.size for v in columns.values()])
        if n == 0 or any(
            v.ndim > 1 or (v.ndim == 1 and v.size != n)
            or not np.isfinite(v).all() for v in columns.values()
        ) or (t_peri.ndim == 1 and t_peri.size != n):
            raise ValueError("Orbit draw columns must be finite and have the same length.")
        if np.any(columns["period"] <= 0):
            raise ValueError("Orbital periods must be positive.")
        if not np.isfinite(t_peri.jd).all():
            raise ValueError("Periastron times must be finite.")
        self.t_peri = (t_peri.copy() if t_peri.ndim
                       else t_peri.reshape(1)[np.zeros(n, dtype=int)])
        self.prior = prior
        self.date_scale = t_peri.scale if date_scale is None else date_scale
        for name in self._columns:
            value = columns.get(name)
            setattr(self, name, None if value is None else np.broadcast_to(value, (n,)).copy())

    def __len__(self):
        return self.period.size

    def take(self, indices):
        """Select or resample rows, keeping every column paired."""
        indices = np.atleast_1d(indices)
        columns = {name: getattr(self, name)[indices]
                   for name in self._columns if getattr(self, name) is not None}
        return type(self)(t_peri=self.t_peri[indices], prior=self.prior,
                          date_scale=self.date_scale, **columns)


def draw_orbits(planet, Ntrials=10000, limit_inc_lt90=True):
    """Draw independent Gaussian or marginal KDE inputs from a Planet once.

    For fitted joint samples, construct an OrbitDraws instead; equal-length
    input arrays on a Planet still represent independent KDE inputs.
    Eccentricity draws are conditioned to the elliptical-orbit range [0, 1).
    """
    from types import SimpleNamespace

    draws = SimpleNamespace()
    # determine length of input values:
    if type(planet.sma) == tuple:
        draws.prior = 'Gaussian'
    else:
        draws.prior = 'KDE'

    ### If provided input values are tuples, draw from Gaussian distributions:
    if draws.prior == 'Gaussian':
        draws.sma = MonteCarloIt(planet.sma, N = Ntrials)
        draws.ecc = _draw_truncated_normal(planet.ecc, Ntrials)
        draws.argp = MonteCarloIt(planet.argp, N = Ntrials)
        draws.period = MonteCarloIt([planet.period[0]*planet.period_unit.to(u.yr),
                                    planet.period[1]*planet.period_unit.to(u.yr)],
                                    N = Ntrials)
        draws.Mstar = MonteCarloIt(planet.Mstar, N = Ntrials)
        draws.distance = MonteCarloIt(planet.distance, N = Ntrials)
        try:
            # if inc = nan
            if np.isnan(planet.inc):
                # draw inc from cos(i) uniform dist:
                if limit_inc_lt90:
                    cosi = np.random.uniform(0.0,0.985, Ntrials)
                else:
                    cosi = np.random.uniform(-0.985,0.985,Ntrials)
                draws.inc = np.degrees(np.arccos(cosi))
            # if inc is single value:
            elif type(planet.inc) == int or type(planet.inc) == float:
                # just make an array at that value
                draws.inc = np.array([planet.inc]*Ntrials)
            # if inc is a tuple:
            elif type(planet.inc) == list:
                # draw from a normal distribution
                draws.inc = MonteCarloIt(planet.inc, N = Ntrials)
        except ValueError:
            draws.inc = MonteCarloIt(planet.inc, N = Ntrials)

        # if the planet mass entered is an Msini:
        if planet.Mp_is_Mpsini:
            # draw from normal distribution:
            draws.Mpsini = MonteCarloIt(planet.Mpsini, N = Ntrials)
            # and divide by sin(i)
            draws.Mp = draws.Mpsini / np.sin(np.radians(draws.inc))
        else:
            # otherwise draw from normal distribiton:
            draws.Mp = MonteCarloIt(planet.Mp, N = Ntrials)
        draws.Mp = draws.Mp * planet.mass_unit.to(u.Mearth)

        try:
            if np.isnan(planet.lan):
                draws.lan = np.random.uniform(size = Ntrials) * 360
            elif type(planet.lan) == int or type(planet.lan) == float:
                draws.lan = np.array([planet.lan]*Ntrials)
        except ValueError:
            draws.lan = MonteCarloIt(planet.lan, N = Ntrials)

    ### If provided input values are arrays, draw from KDE distributions:

    if draws.prior == 'KDE':
        draws.sma = _draw_from_kde(planet.sma, Ntrials)
        draws.ecc = _draw_from_kde(planet.ecc, Ntrials, bounds=(0.0, 1.0))
        draws.argp = _draw_from_kde(planet.argp, Ntrials)
        draws.period = _draw_from_kde(planet.period, Ntrials)
        draws.period = draws.period * planet.period_unit.to(u.yr)
        draws.Mstar = _draw_from_kde(planet.Mstar, Ntrials)
        draws.distance = _draw_from_kde(planet.distance, Ntrials)

        ## inc:
        try:
            # if inc = nan
            if np.isnan(planet.inc):
                # draw inc from cos(i) uniform dist:
                if limit_inc_lt90:
                    cosi = np.random.uniform(0.0,0.985, Ntrials)
                else:
                    cosi = np.random.uniform(-0.985,0.985,Ntrials)
                draws.inc = np.degrees(np.arccos(cosi))
            # if inc is single value:
            elif type(planet.inc) == int or type(planet.inc) == float:
                # just make an array at that value
                draws.inc = np.array([planet.inc]*Ntrials)
            # if inc is a tuple:
            else:
                # draw from KDE
                draws.inc = _draw_from_kde(planet.inc, Ntrials)
        except ValueError:
            draws.inc = _draw_from_kde(planet.inc, Ntrials)
        ## mass:
        # if the planet mass entered is an Msini:
        if planet.Mp_is_Mpsini:
            # draw from KDE:
            draws.Mpsini = _draw_from_kde(planet.Mpsini, Ntrials)
            # and divide by sin(i)
            draws.Mp = draws.Mpsini / np.sin(np.radians(draws.inc))
        else:
            # otherwise draw from KDE:
            draws.Mp = _draw_from_kde(planet.Mp, Ntrials)
        draws.Mp = draws.Mp * planet.mass_unit.to(u.Mearth)
        ## lan:
        try:
            if np.isnan(planet.lan):
                draws.lan = np.random.uniform(size = Ntrials) * 360
            elif type(planet.lan) == int or type(planet.lan) == float:
                draws.lan = np.array([planet.lan]*Ntrials)
        except ValueError:
            draws.lan = _draw_from_kde(planet.lan, Ntrials)

    t_peri = planet._sample_periastron(Ntrials)
    columns = {name: getattr(draws, name) for name in OrbitDraws._columns
               if hasattr(draws, name)}
    return OrbitDraws(t_peri=t_peri, prior=draws.prior,
                      date_scale=planet.t0_scale, **columns)


class OrbitSim:
    """Project a Planet's independent draws or an explicit set of orbit rows.

    Numeric dates are decimal years. Use ``from_draws`` with an Astropy Time
    to specify the observing epoch and time scale explicitly. Positions,
    velocities, accelerations, RA/Dec offsets, separation, PA and viewing
    phases retain the existing output attributes. The decimal-year
    displays ``t0`` and ``nearest_peri`` use ``time_scale``, the
    continuous scale used for the propagation.
    """

    def __init__(self, planet, date, Ntrials=10000, limit_inc_lt90=True):
        self._propagate(draw_orbits(planet, Ntrials, limit_inc_lt90), date)

    @classmethod
    def from_draws(cls, draws, date):
        """Project the supplied orbit rows without any resampling."""
        sim = cls.__new__(cls)
        sim._propagate(draws, date)
        return sim

    def _propagate(self, draws, date):
        if not isinstance(date, Time):
            date = Time(date, format="decimalyear", scale=draws.date_scale)
        if not date.isscalar:
            raise ValueError("OrbitSim requires a single observation time.")
        for name in ("sma", "ecc", "inc", "argp", "lan", "period", "Mstar",
                     "Mp", "distance"):
            setattr(self, name, getattr(draws, name))
        if draws.Mpsini is not None:
            self.Mpsini = draws.Mpsini
        self.prior = draws.prior
        self.time_scale = _orbit_time_scale(draws.t_peri.scale)
        t_peri = getattr(draws.t_peri, self.time_scale)
        date = getattr(date, self.time_scale)
        self.t0 = t_peri.decimalyear
        # Work in the fit's uniform scale, using elapsed Julian years.
        cycles = (date - t_peri).to_value(u.yr) / self.period
        self.Nperiods = np.remainder(cycles, 1.0)
        self.deltaT = self.Nperiods * self.period
        self.nearest_peri = (t_peri + np.floor(cycles) * self.period * u.yr).decimalyear
        self.Meananom = self.Nperiods * (2 * np.pi)
        # Compute kepler's constant:
        self.kep = KeplersConstant(self.Mstar*u.Msun,self.Mp*u.Mearth)
        # compute position:
        pos, vel, acc = KeplerianToCartesian(self.sma,self.ecc,self.inc,self.argp,
                                             self.lan,self.Meananom,self.kep)
        self.pos = pos
        self.vel = vel
        self.acc = acc
        # Convert au to mas:
        self.dec_mas = (pos[:,0].value / self.distance)*1000
        self.ra_mas = ((pos[:,1].value / self.distance)*1000)
        # compute separation:
        self.sep_mas = np.sqrt(self.ra_mas**2 + self.dec_mas**2)
        self.pa_deg = np.degrees(np.arctan2(self.ra_mas, self.dec_mas))
        # compute phase angle for each point:
        phases = []
        for i in range(len(self.sma)):
            phase = GetPhaseAngle(self.Meananom[i], self.ecc[i], self.inc[i], self.argp[i])
            phases.append(phase)
        self.phases = phases

def GetSepPAContrastOverTime(
    planet, dates, planet_radius=None, Ntrials=10000, geometric_albedo=0.5
):
    """Simulate orbital observables and reflected contrast across dates.

    Each sample column tracks the same orbit at every date.
    Summary percentiles for position angle are computed after unwrapping each
    date's samples around their circular mean. Reflected contrast is computed
    with a Lambertian phase function and a constant geometric albedo:
    ``contrast = geometric_albedo * (planet_radius / separation)**2 * Phi``,
    where ``Phi(alpha) = (sin(alpha) + (pi - alpha) * cos(alpha)) / pi`` and
    ``alpha`` is the phase angle in radians.

    Args:
        planet (Planet or OrbitDraws): Independent input model or aligned
            joint draws. OrbitDraws uses all supplied rows without resampling.
        dates (array-like or Time): Numeric dates are decimal years in
            the model's input scale; Astropy Time can specify another
            scale and is converted without changing the instant.
            Input order is preserved; scalars are accepted.
        planet_radius (float, array-like, or astropy.units.Quantity): Planet
            radius in Earth radii. A scalar is broadcast to all trials; an
            array must align with the orbit rows. When omitted, use the
            radius column on the supplied OrbitDraws.
        Ntrials (int, optional): Number of independent draws for a Planet,
            default 10000. Not used when passing OrbitDraws.
        geometric_albedo (float, optional): Constant geometric albedo used
            for all samples. Must be finite and nonnegative. Defaults to 0.5.

    Returns:
        dict: Results containing the date array and nested ``separation_mas``
        and ``position_angle_deg`` dictionaries. Each contains a ``samples``
        array shaped ``(n_dates, Ntrials)`` plus ``p16``, ``median``, and
        ``p84`` summary arrays shaped ``(n_dates,)``. The ``ra_mas``,
        ``dec_mas``, ``phase_angle_deg``, and ``reflected_contrast`` entries
        have the same structure: ``samples`` arrays shaped
        ``(n_dates, Ntrials)`` and percentile summaries shaped ``(n_dates,)``.

    Raises:
        ValueError: If ``dates`` is not one-dimensional or contains no dates
            or non-finite values, if the radius is invalid or does not match
            ``Ntrials``, or if the geometric albedo is negative or non-finite.
    """
    observation_times = dates if isinstance(dates, Time) else None
    dates = np.asarray(dates.decimalyear if observation_times is not None else dates,
                       dtype=float)
    if dates.ndim == 0:
        dates = dates.reshape(1)
    if dates.ndim != 1:
        raise ValueError("dates must be a one-dimensional sequence.")
    if dates.size == 0 or not np.isfinite(dates).all():
        raise ValueError("dates must contain at least one finite date.")

    supplied_draws = isinstance(planet, OrbitDraws)
    if supplied_draws:
        Ntrials = len(planet)
        if planet_radius is None:
            planet_radius = planet.planet_radius
    if planet_radius is None:
        raise ValueError("Supply planet_radius or include it in OrbitDraws.")
    if isinstance(planet_radius, u.Quantity):
        radius_earth = np.asarray(
            planet_radius.to_value(u.R_earth), dtype=float
        )
    else:
        radius_earth = np.asarray(planet_radius, dtype=float)
    if radius_earth.ndim > 1:
        raise ValueError("planet_radius must be a scalar or one-dimensional.")
    if radius_earth.ndim == 1 and radius_earth.size != Ntrials:
        raise ValueError("planet_radius array must contain exactly Ntrials values.")
    if not np.isfinite(radius_earth).all() or np.any(radius_earth < 0):
        raise ValueError("planet_radius values must be finite and nonnegative.")

    geometric_albedo = float(geometric_albedo)
    if not np.isfinite(geometric_albedo) or geometric_albedo < 0:
        raise ValueError("geometric_albedo must be finite and nonnegative.")
    radius_au = radius_earth * u.R_earth.to(u.AU)

    separation_samples = []
    angle_samples = []
    ra_samples = []
    dec_samples = []
    phase_samples = []
    contrast_samples = []
    draws = planet if supplied_draws else draw_orbits(planet, Ntrials)
    if observation_times is None:
        date_scale = planet.date_scale if supplied_draws else getattr(planet, "t0_scale", "utc")
        observation_times = Time(dates, format="decimalyear", scale=date_scale)
    elif observation_times.isscalar:
        observation_times = observation_times.reshape(1)
    for i, date in enumerate(observation_times):
        points = OrbitSim.from_draws(draws, date)
        separation_samples.append(points.sep_mas)
        angle_samples.append(np.mod(points.pa_deg, 360.0))
        ra_samples.append(points.ra_mas)
        dec_samples.append(points.dec_mas)
        phase_samples.append(points.phases)
        x,y = GetOrbitPlaneOfOrbit_at_single_moment(points.sma*u.au, 
                                                    points.ecc, points.Meananom)
        separation_au = np.sqrt(x.value**2+y.value**2)
        phase_radians = np.deg2rad(points.phases)
        lambert_phase = (
            np.sin(phase_radians)
            + (np.pi - phase_radians) * np.cos(phase_radians)
        ) / np.pi
        contrast_samples.append(
            geometric_albedo
            * (radius_au / separation_au) ** 2
            * np.clip(lambert_phase, 0.0, 1.0)
        )
        update_progress(i+1,len(dates))

    separation_samples = np.asarray(separation_samples)
    angle_samples = np.asarray(angle_samples)
    ra_samples = np.asarray(ra_samples)
    dec_samples = np.asarray(dec_samples)
    phase_samples = np.asarray(phase_samples)
    contrast_samples = np.asarray(contrast_samples)
    separation_percentiles = np.percentile(
        separation_samples, [16, 50, 84], axis=1
    )

    angle_radians = np.deg2rad(angle_samples)
    angle_centers = np.rad2deg(np.arctan2(
        np.mean(np.sin(angle_radians), axis=1),
        np.mean(np.cos(angle_radians), axis=1),
    )) % 360.0
    angle_offsets = (angle_samples - angle_centers[:, np.newaxis] + 180.0) % 360.0 - 180.0
    angle_percentiles = np.percentile(angle_offsets, [16, 50, 84], axis=1)
    angle_percentiles = (angle_percentiles + angle_centers) % 360.0

    ra_percentiles = np.percentile(ra_samples, [16, 50, 84], axis=1)
    dec_percentiles = np.percentile(dec_samples, [16, 50, 84], axis=1)
    phase_percentiles = np.percentile(phase_samples, [16, 50, 84], axis=1)
    contrast_percentiles = np.percentile(
        contrast_samples, [16, 50, 84], axis=1
    )

    return {
        "dates": dates,
        "separation_mas": {
            "samples": separation_samples,
            "p16": separation_percentiles[0],
            "median": separation_percentiles[1],
            "p84": separation_percentiles[2],
        },
        "position_angle_deg": {
            "samples": angle_samples,
            "p16": angle_percentiles[0],
            "median": angle_percentiles[1],
            "p84": angle_percentiles[2],
        },
        "ra_mas": {
            "samples": ra_samples,
            "p16": ra_percentiles[0],
            "median": ra_percentiles[1],
            "p84": ra_percentiles[2],
        },
        "dec_mas": {
            "samples": dec_samples,
            "p16": dec_percentiles[0],
            "median": dec_percentiles[1],
            "p84": dec_percentiles[2],
        },
        "phase_angle_deg": {
            "samples": phase_samples,
            "p16": phase_percentiles[0],
            "median": phase_percentiles[1],
            "p84": phase_percentiles[2],
        },
        "reflected_contrast": {
            "samples": contrast_samples,
            "p16": contrast_percentiles[0],
            "median": contrast_percentiles[1],
            "p84": contrast_percentiles[2],
        },
    }


def MakeCloudPlot(points, lim = None, plot_contours = True, figsize = (9,7),
                  colorby = 'phase', geometric_albedo = 0.5, radius = None):
    ''' For an OrbitSim object, make a plot of the array of points at a specific date.

    args:
        points [OrbitSim object]: OrbitSim object created from a Planet object
        lim [int]: limit of plot axis in mas
        plot_contours [bool]: if True, plot 1, 2, and 3 sigma contour lines. Default = True
        colorby [str]: select if you want to color the points by viewing phase or flux contrast. Either
            enter 'phase' or 'contrast. Default = 'phase
        geometric_albedo [flt]: if colorby = 'contrast', provide the geometric albedo. Default = 0.5
        radius [astropy units object]: if colorby = 'contrast', provide the planet radius as 
            an astropy units object, ex: 1*u.Rjup

    Returns:
        matplotlib.figure.Figure: The generated orbit plot.
    '''
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize = figsize)
    plt.scatter(0,0, marker='*',color='orange',s=300, zorder=10)
    linestyles=[':','--','-']
    if colorby == 'phase':
        pp = ax.scatter(points.ra_mas,points.dec_mas, ls='None', marker='.', 
                    alpha = 0.7, 
                    c=points.phases, cmap='viridis', s=0.1)
        cbarlabel = 'Viewing Phase [deg]'
    elif colorby == 'contrast':
        x,y = GetOrbitPlaneOfOrbit_at_single_moment(points.sma*u.au, 
                                                    points.ecc, points.Meananom)
        separation_au = np.sqrt(x.value**2+y.value**2)
        phase_radians = np.deg2rad(points.phases)
        lambert_phase = (
            np.sin(phase_radians)
            + (np.pi - phase_radians) * np.cos(phase_radians)
                ) / np.pi
        radius_au = radius.to_value(u.au)
        contrast = geometric_albedo * (radius_au / separation_au) ** 2 \
            * np.clip(lambert_phase, 0.0, 1.0)
        from matplotlib.colors import LogNorm
        
        pp = ax.scatter(points.ra_mas,points.dec_mas, ls='None', marker='.', 
                            alpha = 0.7, 
                            c=contrast, cmap='viridis', s=0.1, norm=LogNorm())
        cbarlabel = 'Planet/Star Flux Contrast'
        
        
    if plot_contours:
        H, xbins, ybins, midpoints, clevels = GetHist(points.ra_mas, points.dec_mas, sigmas = [1,2,3])
        contour_data = gaussian_filter(H.T, sigma=2)
        clevels = np.unique(clevels)
        clevels = clevels[
            (clevels > contour_data.min()) & (clevels < contour_data.max())
        ]
        if clevels.size:
            ax.contour(*midpoints, contour_data, levels=clevels,
                       linewidths=3, linestyles=linestyles[:len(clevels)],
                       colors=['orange'] * len(clevels))
    cbar = plt.colorbar(pp)
    cbar.ax.set_ylabel(cbarlabel)
    if not lim:
        lim = max(points.sep_mas) + 0.2*max(points.sep_mas)
    #ax.set_aspect('equal')
    ax.set_xlim(-lim,lim)
    ax.set_ylim(-lim,lim)
    ax.invert_xaxis()
    ax.set_xlabel('$\\Delta$RA [mas]')
    ax.set_ylabel('$\\Delta$DEC [mas]')
    ax.grid(ls=':')
    return fig


def MakeKDEPlot(points, lim = None, kdesize = 50j, plot_contours = True, sigmas = [1,2,3], figsize = (9,7)):
    ''' For an OrbitSim object, make a plot of the probability density of points at a specific date.

    args:
        points [OrbitSim object]: OrbitSim object created from a Planet object
        lim [int]: limit of plot axis in mas
        kdesize [complex int]: Input to np.mgrid for KDE size

    Returns:
        matplotlib.figure.Figure: The generated KDE plot.
    '''
    import matplotlib.pyplot as plt
    ind = np.isfinite(points.dec_mas)

    kde, xmin, ymin, xmax, ymax = GetKDE(points.ra_mas[ind],points.dec_mas[ind], size=kdesize)
    kdenormed = kde/np.sum(kde) # sums to 1 -> it's a PDF

    fig,ax = plt.subplots(figsize = figsize)
    plt.scatter(0,0, marker='*',color='orange',s=300, zorder=10)
    a = ax.imshow(kdenormed, cmap=plt.cm.gist_earth_r, extent=[xmin, xmax, ymin, ymax], origin='lower')
    cbar = plt.colorbar(a)
    cbar.ax.set_ylabel('Probability Density')
    if plot_contours:
        linestyles=[':','--','-']
        clevels = GetCLevels(kdenormed, sigmas = sigmas)
        xe = np.linspace(xmin,xmax,kde.shape[0]+1)
        ye = np.linspace(ymin,ymax,kde.shape[0]+1)
        midpoints = (xe[1:] + xe[:-1])/2, (ye[1:] + ye[:-1])/2
        CS1 = ax.contour(*midpoints, gaussian_filter(kdenormed, sigma=1), levels = clevels, 
                      linewidths=3, linestyles = linestyles, colors=['orange']*len(linestyles))
    if not lim:
        lim = max(points.sep_mas) + 0.2*max(points.sep_mas)
    ax.set_xlim(-lim,lim)
    ax.set_ylim(-lim,lim)
    ax.invert_xaxis()
    #ax.set_aspect('equal')
    ax.set_xlabel('$\\Delta$RA [mas]')
    ax.set_ylabel('$\\Delta$DEC [mas]')
    ax.grid(ls=':')
    return fig


def GetGaiaOrbitalElementsWithNSSTools(GaiaDR3_sourceid):
    ''' For solutions in Gaia DR3 Non-single star catalog (NSS) with solution type "Orbital",
    query the NSS catalog, retrieve Thiele Innes elements, anf convert them to Campbell elements.

    Args:
        GaiaDR3_sourceid (str): Gaia DR3 source id

    Returns:
        dict: Campbell elements
    '''
    from astroquery.gaia import Gaia
    from nsstools import NssSource
    st = ''' select * from gaiadr3.nss_two_body_orbit where source_id = 
        '''+str(GaiaDR3_sourceid)
    j = Gaia.launch_job(st)
    r = j.get_results()
    r = r.to_pandas()
    r['source_id'] = r['SOURCE_ID']
    source = NssSource(r, indice=0)
    camp = source.campbell()

    T0 = 2016.0 + (r['t_periastron'][0]*u.d.to(u.yr)) # # days since 2016.0
    elements = {"sma [mas]":[camp['a0'][0],camp['a0_error'][0]],
                'ecc':[r['eccentricity'][0], r['eccentricity_error'][0]],
                'inc [deg]':[camp['inclination'][0],camp['inclination_error'][0]],
                'argp [deg]': [camp['arg_periastron'][0],camp['arg_periastron_error'][0]],
                'lan [deg]': [camp['nodeangle'][0],camp['nodeangle_error'][0]],
                'T0 [yr]': [T0,r['t_periastron_error'][0]*u.d.to(u.yr)],
                'P [d]': [r['period'][0], r['period_error'][0]],
                'Chi2':r['obj_func'][0],
                'GOF':r['goodness_of_fit'][0],
                'Efficiency': r['efficiency'][0],
                'Significance':r['significance'][0]
               }
    return elements



def GetFracWithinAperture(planet, sigma_t0, sigma_argp, aperture_size):
    """Estimate the fraction of simulated positions within an aperture.

    Args:
        planet (Planet): Planet model to simulate.
        sigma_t0 (float): Periastron-time uncertainty in days.
        sigma_argp (float): Argument-of-periastron uncertainty in degrees.
        aperture_size (float or sequence of float): Aperture radius or radii
            in milliarcseconds.

    Returns:
        float or list of float: Fraction of simulated positions within each
        aperture.

    Note:
        This function updates ``planet.t0`` and ``planet.argp`` with the
        supplied uncertainties.
    """
    argp = [planet.argp[0], sigma_argp]
    t0 = [planet.t0[0], sigma_t0*u.d.to(u.yr)]
    planet.t0 = t0
    planet.argp = argp
    points = OrbitSim(planet, planet.date_of_max_elongation)
    sep = np.sqrt(
        (points.ra_mas - planet.ras_mean_params[planet.ind_of_max_elongation[0]])**2 +
        (points.dec_mas - planet.decs_mean_params[planet.ind_of_max_elongation[0]])**2
        )
    if type(aperture_size) == float or type(aperture_size) == int:
        stats = np.where(sep < aperture_size)[0].shape[0]/sep.shape[0]
    else:
        stats = []
        for ap in aperture_size:
            stats.append(np.where(sep < ap)[0].shape[0]/sep.shape[0])
    return stats

def QuantifyErrorImprovement(planet, T0_err_array, argp_err_array, aperture_size):
    """Compute aperture probabilities over time and angle uncertainties.

    Args:
        planet (Planet): Planet model to simulate.
        T0_err_array (numpy.ndarray): Periastron-time uncertainties in days.
        argp_err_array (numpy.ndarray): Argument-of-periastron uncertainties
            in degrees.
        aperture_size (sequence of float): Aperture radii in milliarcseconds.

    Returns:
        numpy.ndarray: Fractions within the apertures, with axes ordered as
        aperture size, periastron-time uncertainty, and argument uncertainty.

    Note:
        The function updates ``planet.t0`` and ``planet.argp`` for each
        uncertainty pair; the final values remain on ``planet``.
    """
    if type(aperture_size) == float or type(aperture_size) == int:
        probarrs = np.empty((1, T0_err_array.shape[0], argp_err_array.shape[0])) * np.nan
    else:
        probarrs = np.empty((len(aperture_size), T0_err_array.shape[0], argp_err_array.shape[0])) * np.nan

    for i,sigt in enumerate(T0_err_array):
        for j,sigar in enumerate(argp_err_array):
            g = GetFracWithinAperture(planet, sigt, sigar, aperture_size)
            for p in range(probarrs.shape[0]):
                probarrs[p,i,j] = g[p]
        update_progress(i+1,T0_err_array.shape[0])
    return probarrs

def GetContours(arr, levels = [0.16,0.5,0.84]):
    """Calculate density thresholds for cumulative-probability contours.

    Args:
        arr (numpy.ndarray): Two-dimensional histogram or density array.
        levels (sequence of float, optional): Enclosed probability levels.
            Defaults to ``[0.16, 0.5, 0.84]``.

    Returns:
        numpy.ndarray: Sorted density thresholds corresponding to ``levels``.
    """
    Hflat = arr.T.flatten()
    inds = np.argsort(Hflat)[::-1]
    Hflat = Hflat[inds]
    sm = np.cumsum(Hflat)
    sm /= sm[-1]
    V = np.empty(len(levels))
    for i, v0 in enumerate(levels):
        try:
            V[i] = Hflat[sm <= v0][-1]
        except IndexError:
            V[i] = Hflat[0]
    clevels = np.sort(V)
    return clevels
