"""Blind English physics cues. Every column in a relation must have evidence."""

import re


# Columns are conjunctive. Within a column, alternatives include inflections.
_RELATIONS = r"""
flight     projectil* launch* throw* toss* drop* free_fall fall* | range height time speed veloc* angle
accel      constant uniform* steady | acceler* deceler* | speed veloc* displacement distance time
relative   relative overtak* overtook catch* approach* moving_frame upstream downstream | time speed veloc* distance
impact     collid* collision impact recoil explos* explod* rebound | speed veloc* impulse momentum kinetic*
impulse    impulse momentum rebound collision | force time interval duration
tension    pulley string rope cable elevator | tension acceler* apparent_weight
incline    incline* slope ramp inclined_plane | normal friction acceler* slip* slid* angle
friction   friction rough | minimum maximum threshold stop* slid* slip* coefficient
circle     circular centripetal loop bend curve banked | radius | speed veloc* tension force acceler*
height     climb* lift* rais* ascend* descend* fall* drop* slid* ramp pendulum | height vertical gravitational | speed veloc* energy work
spring     spring elastic* | stretch* compress* extension displacement | energy work speed veloc* maximum
work       force drag friction | displacement distance speed veloc* | work power
balance    pivot* hinge* lever ladder fulcrum beam seesaw | equilibrium balanc* horizontal tension torque
rotation   angular spin* rotat* revol* | inertia torque | speed veloc* energy acceler* time
rolling    roll* | radius wheel sphere cylinder disk disc hoop ball | speed veloc* acceler* energy angular
orbit      planet* satellite* orbit* star gravitat* | distance escape orbital radius altitude | speed veloc* period energy
period     oscillat* pendulum harmonic vibrat* | period frequenc* angular_frequency
harmonic   oscillat* pendulum harmonic vibrat* | amplitude equilibrium displacement | speed energy acceler* force
resonance  driv* forc* damp* resonance | oscillat* vibrat* | amplitude frequenc* power
strain     young* stress strain elastic* modulus | stretch* compress* extension elongat* deform*
hydraulic  liquid water mercury fluid | depth column submerg* hydraulic | pressure force level height
buoyant    buoyan* float* displac* immers* sink* submerg* | density volume fraction weight level
flow       pipe tube nozzle hole jet stream* | flow* leak* fluid water liquid | pressure speed veloc* rate area
state      gas piston | pressure volume | temperature density mole*
gaswork    expan* compress* piston thermodynamic* cycle isotherm* adiabat* | gas pressure volume | work heat energy
engine     engine refrigerator carnot heat_pump thermodynamic* | efficiency performance work heat
thermal    mix* calorimet* thermal_equilibrium specific_heat | heat temperature energy mass
phase      melt* freez* boil* latent* evaporat* condens* | heat energy mass temperature
transfer   thermal_conduct* insulat* radiat* blackbody black_body emissiv* | temperature | power rate loss flux
kinetic    gas molecular molecule* particle* | temperature | speed veloc* kinetic* mean_free_path
expansion  thermal_expansion expand* contract* | temperature heated cool* | length diameter volume
coulomb    charge* electrostatic* coulomb | distance separation apart corner* vertex | force field potential energy
gauss      symmetr* sphere shell cylinder plane gauss* | charge* electrostatic* | field flux potential
voltage    electron proton ion charged_particle charge | potential* voltage | speed veloc* kinetic* acceler* work
capacit    capacitor capacitance | plate* dielectric battery separation connect* disconnect* | energy potential* voltage field charge capacitance
network    series parallel network bridge | resistor resistance capacit* | equivalent total effective current voltage
resist     wire conductor resistivity | length diameter radius cross_section* | resistance current
loop       battery cell source emf kirchhoff | resistor resistance circuit | current voltage potential*
joule      current voltage resistor resistance | power dissipat* heat* electrical_energy
transient  capacitor inductor inductance | switch* discharg* time_constant | time charge current voltage
ac         alternating sinusoidal* impedance rms reactance | current voltage power phase frequenc*
cyclotron  magnetic* | electron proton ion particle* charge* | radius orbit* path deflect* period
wire       current | wire loop coil conductor rod | magnetic* | torque force equilibrium
ampere     current | wire loop coil solenoid conductor | magnetic_field induction flux_density
induced    magnetic* magnet flux | mov* chang* var* rotat* slid* enter* induc* | emf voltage current charge
intensity  point_source isotropic* loudspeaker lamp | distance radius | power intensity flux
wave       wave* sound | speed veloc* wavelength | frequenc* period
standing   standing_wave harmonic* node antinode overtone fundamental resonan* | string pipe tube wave* | length frequenc* tension
doppler    doppler approach* reced* moving* | source sound observer signal | frequenc* wavelength pitch
fringe     interfer* coherent slit fringe diffract* grating | wavelength phase path_difference spacing maximum minimum
snell      light ray beam | refract* incidence critical_angle total_internal | angle index speed
image      lens* mirror* focal* | image object focus* | distance position size height magnification
polar      polariz* polaris* analyzer analyser | intensity transmit* angle
photo      photoelectric* photoelectron* work_function stopping_potential | kinetic* wavelength energy potential* frequenc*
spectra    atom* quantum photon electron* | transition* emit* absorb* energy_level | wavelength energy frequenc*
matter     de_broglie electron neutron particle* | wavelength | momentum mass speed kinetic*
nuclear    nucleus nuclei fusion fission nuclear | mass* | energy releas* defect
decay      radioactiv* half_life decay* | remain* activit* fraction time number
relativity relativistic* lorentz speed_of_light | frame observer proper dilation contraction | length time speed energy
error      uncertain* measurement* error | relative fractional percent* precision
"""

# Opposite signs veto only the named relations. Mixed regimes stay unknown.
_CONDITIONS = r"""
flight,height,work,accel      drag air_resistance air_friction | vacuum dragless
incline,height,friction,work,tension,rolling  rough friction | smooth frictionless
rolling,friction             slip* skid* | pure_rolling
impact                       elastic | inelastic* stick_together stuck_together
period,harmonic,resonance    damp* | undamped
period,harmonic              small_angle* small_oscillat* | large_angle* large_oscillat*
flow                         viscous viscosity | inviscid ideal_fluid
flow                         compressible | incompressible
state,gaswork                isotherm* constant_temperature fixed_temperature | adiabat* thermally_insulated
state,gaswork                isobar* constant_pressure fixed_pressure | isochor* constant_volume fixed_volume
network                      series | parallel
capacit                      constant_voltage fixed_voltage battery_remains_connected | isolated disconnected fixed_charge constant_charge
loop,network,wire,ampere     alternating_current | direct_current steady_current
standing                     closed_end closed_at_one_end | open_at_both_ends both_ends_open
fringe                       coherent | incoherent
image                        convex_lens concave_mirror converging_lens | concave_lens convex_mirror diverging_lens
"""


def _compile(table):
    for row in table.strip().splitlines():
        name, groups = row.split(maxsplit=1)
        patterns = []
        for group in groups.split("|"):
            terms = group.replace("*", r"\w*").split()
            body = "|".join(terms).replace("_", " ")
            patterns.append(re.compile(r"\b(?:" + body + r")(?:s|es|ed|ing)?\b"))
        yield name, tuple(patterns)


_RULES = tuple(_compile(_RELATIONS))
_GUARDS = tuple((name.split(","), pair) for name, pair in _compile(_CONDITIONS))
_ASK = re.compile(r"\b(?:find|calculate|derive|what|how|which|determine|obtain|compute|estimate|evaluate|show that)\b")
_BEFORE = re.compile(
    r"\b(?:no|not|non|without|zero|neglect\w*|negligible|ignor\w*|absence of|free of)"
    r"(?: (?:an?|the|any|effect of|effects of|external|kinetic|static|sliding|air|significant)){0,3} $"
)
_AFTER = re.compile(
    r" (?:coefficient )?(?:(?:is|are|can be|may be|to be|assumed to be) )?"
    r"(?:absent|free|negligible|ignored|neglected|zero|0(?!\.\d))\b"
)


def _mentions(pattern, text):
    for hit in pattern.finditer(text):
        start = hit.start()
        negated = _BEFORE.search(text[max(0, start - 60):start]) or _AFTER.match(text, hit.end())
        yield start, -1 if negated else 1


def features(stem: str):
    """Return relation weights and signed conditions from only this stem."""
    text = re.sub(r"[\s_‐‑–—-]+", " ", stem.casefold())
    query = max((m.end() for m in _ASK.finditer(text)), default=len(text))
    weights = {}
    for name, groups in _RULES:
        seen = set()
        for pattern in groups:
            positions = [start for start, sign in _mentions(pattern, text) if sign > 0]
            if not positions:
                break
            seen.update(positions)
        else:
            if len(seen) < len(groups):
                continue
            # The last column lists likely unknowns.
            weights[name] = 1.5 if positions[-1] >= query else 1.0

    conditions = []
    for _, pair in _GUARDS:
        evidence = {polarity * sign for polarity, pattern in zip((1, -1), pair)
                    for _, sign in _mentions(pattern, text)}
        conditions.append(sum(evidence))
    return weights, tuple(conditions)


def similarity(left, right) -> float:
    """Regularized weighted Dice overlap after excluding incompatible operations."""
    a, a_signs = left
    b, b_signs = right
    shared = a.keys() & b.keys()
    for (scope, _), x, y in zip(_GUARDS, a_signs, b_signs):
        if x * y < 0:
            shared.difference_update(scope)
    matched = sum(min(a[key], b[key]) for key in shared)
    return 2.0 * matched / (2.0 + sum(a.values()) + sum(b.values()))
