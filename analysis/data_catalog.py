"""Verified archival record, vessel parameters, and WGS84 gazetteer for ARA Guaraní (R-7).

Every number in this module is tied to an explicit archival or cartographic source:
- Vessel specifications: US Army Design 254 (LT-817), Marietta Manufacturing Co. (1945);
  C.N. Pablo Arguindeguy, *Apuntes sobre los buques de la Armada Argentina*, Tomo VI.
- Operational timeline & radio record: Histarmar (Arguindeguy transcription),
  Fundación Marambio, Gaceta Marinera (Armada Argentina), C.N. Jorge Irigoin (CTA-2 log),
  and Ushuaia naval radio operator testimony (11:35 local, 500 kHz).
- Official honor position: Secretaría de Estado de Marina Resolution B.N.P. 62/919
  (12 January 1959): Mv. 161° del Cabo Buen Suceso, distancia 6,5 millas.
- Geographic coordinates: Verified against OpenStreetMap / Wikipedia GeoData / GMRT shoreline.

Note on time zones in Argentina (October 1958):
Argentina observed UTC-3 (ART, standard/summer naval zone time P/O; UTC = local + 3h).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

NM_TO_M = 1852.0
STATUTE_MILE_TO_M = 1609.344
KNOT_TO_MS = 1852.0 / 3600.0
KM_TO_M = 1000.0

# Reference date/time for geomagnetic field and astronomical calculations
CASUALTY_DATE = datetime(1958, 10, 15, 14, 35, 0, tzinfo=timezone.utc)  # 11:35 ART (UTC-3)
DEPARTURE_USHUAIA_UTC = datetime(1958, 10, 14, 9, 0, 0, tzinfo=timezone.utc)  # 06:00 ART
CTA2_TAKEOFF_UTC = datetime(1958, 10, 15, 8, 0, 0, tzinfo=timezone.utc)  # 05:00 ART
LAST_CONTACT_UTC = datetime(1958, 10, 15, 14, 35, 0, tzinfo=timezone.utc)  # 11:35 ART
OIL_SLICK_SIGHTING_UTC = datetime(1958, 10, 19, 15, 0, 0, tzinfo=timezone.utc)  # ~12:00 ART Oct 19
DEBRIS_RECOVERY_UTC = datetime(1958, 10, 19, 15, 0, 0, tzinfo=timezone.utc)  # Oct 19 (ARA Diaguita)
# Total solar eclipse / astronomical New Moon preceding the storm (NASA Five Millennium Canon)
NEW_MOON_OCT1958_UTC = datetime(1958, 10, 12, 20, 52, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class VesselSpec:
    name: str
    pennant: str
    origin_hull: str
    design: str
    builder: str
    launched_year: int
    crew_lost: int
    loa_m: float          # Length overall (149 ft = 45.42 m)
    lbp_m: float          # Length between perpendiculars (142 ft 2 in = 43.33 m; Arguindeguy 43.0 m)
    beam_m: float         # Extreme beam (33 ft 1 in = 10.20 m)
    draft_m: float        # Full-load mean draft (4.80 m / 16 ft)
    molded_depth_m: float # Molded hull depth / puntal (5.40 m; ARA Charrúa twin sheet)
    displacement_std_t: float
    displacement_full_t: float
    propulsion: str
    power_ihp: float
    max_speed_kn: float
    fuel_type: str        # Heavy residual fuel oil (Bunker C / Navy Special Fuel Oil) for B&W boilers
    fuel_capacity_t: float  # 417 metric tons (~430,000 L = 42.5% of full displacement!)
    fuel_density_kg_m3: float
    freeboard_aft_m: float  # Only ~0.60 m (5.40 m puntal - 4.80 m draft) on open aft towing deck!


ARA_GUARANI = VesselSpec(
    name="ARA Guaraní",
    pennant="R-7",
    origin_hull="US Army LT-817 (Marietta Hull #533; twin sister ARA Charrúa ex-LT-224)",
    design="US Army Design 254 (Large Ocean Tug, steel hull)",
    builder="Marietta Manufacturing Co., Point Pleasant, WV, USA",
    launched_year=1945,
    crew_lost=38,
    loa_m=45.42,
    lbp_m=43.33,
    beam_m=10.20,
    draft_m=4.80,
    molded_depth_m=5.40,
    displacement_std_t=574.0,
    displacement_full_t=982.0,
    propulsion="2x Babcock & Wilcox oil-fired water-tube boilers; 1x Skinner Uniflow 3-cyl steam engine; single screw",
    power_ihp=1200.0,
    max_speed_kn=12.0,
    fuel_type="Bunker C / Navy Special Fuel Oil (heavy residual boiler oil)",
    fuel_capacity_t=417.0,
    fuel_density_kg_m3=960.0,
    freeboard_aft_m=0.60,
)


@dataclass(frozen=True)
class Landmark:
    key: str
    name: str
    lat: float
    lon: float
    role: str
    source: str


# Verified WGS84 reference coordinates (lat, lon in decimal degrees)
LANDMARKS: dict[str, Landmark] = {
    "ushuaia": Landmark(
        "ushuaia", "Base Naval Ushuaia", -54.80731, -68.30841,
        "Departure port (14 Oct 1958, 06:00 ART)", "OSM / SHN",
    ),
    "isla_picton": Landmark(
        "isla_picton", "Isla Picton", -55.07528, -66.88778,
        "Outbound transit via Canal Picton", "Wikipedia GeoData",
    ),
    "isla_lennox": Landmark(
        "isla_lennox", "Isla Lennox", -55.23583, -66.95000,
        "Southern Beagle Channel mouth", "Wikipedia GeoData",
    ),
    "isla_nueva_center": Landmark(
        "isla_nueva_center", "Isla Nueva (centroid)", -55.23060, -66.57214,
        "First storm & hatch-failure emergency reference (10 nm SW)", "OSM / Wikipedia GeoData",
    ),
    "isla_nueva_sw": Landmark(
        "isla_nueva_sw", "Isla Nueva (Punta SW coastline)", -55.26800, -66.62500,
        "SW coastal headland of Isla Nueva (sensitivity check)", "GMRT shoreline",
    ),
    "cabo_san_pio": Landmark(
        "cabo_san_pio", "Cabo San Pío", -55.05615, -66.45239,
        "Southernmost tip of Isla Grande de Tierra del Fuego", "OSM",
    ),
    "bahia_aguirre": Landmark(
        "bahia_aguirre", "Bahía Aguirre", -54.91111, -65.99250,
        "Nearest mainland refuge east of Isla Nueva", "Wikipedia GeoData",
    ),
    "puerto_espanol": Landmark(
        "puerto_espanol", "Puerto Español", -54.90000, -65.96667,
        "Inlet inside Bahía Aguirre; shore search sector", "SHN / GeoNames",
    ),
    "cabo_hall": Landmark(
        "cabo_hall", "Cabo Hall", -54.94702, -65.55585,
        "Reference cape for final truncated radio contact (7 nm S)", "OSM / SHN",
    ),
    "bahia_valentin": Landmark(
        "bahia_valentin", "Bahía Valentín", -54.91667, -65.45000,
        "Bay between Cabo Hall and Cabo Buen Suceso; shore search sector", "GeoNames / SHN",
    ),
    "cabo_buen_suceso": Landmark(
        "cabo_buen_suceso", "Cabo Buen Suceso", -54.94043, -65.39340,
        "Reference cape for oil slick sighting (8 nm SW) and B.N.P. 62/919 (Mv 161°, 6.5 nm)", "OSM / SHN",
    ),
    "bahia_buen_suceso": Landmark(
        "bahia_buen_suceso", "Bahía Buen Suceso", -54.79972, -65.26333,
        "Anchor refuge on west side of Estrecho de Le Maire", "Wikipedia GeoData",
    ),
    "cabo_san_diego": Landmark(
        "cabo_san_diego", "Cabo San Diego", -54.65800, -65.11800,
        "NW entrance to Estrecho de Le Maire", "SHN",
    ),
    "estrecho_le_maire": Landmark(
        "estrecho_le_maire", "Estrecho de Le Maire", -54.83333, -64.91667,
        "30 km tidal strait between Península Mitre and Isla de los Estados", "Wikipedia GeoData",
    ),
    "bahia_franklin": Landmark(
        "bahia_franklin", "Bahía Franklin (Isla de los Estados)", -54.87498, -64.70132,
        "SW bay of Isla de los Estados; shore search sector", "OSM",
    ),
    "bahia_crossley": Landmark(
        "bahia_crossley", "Bahía Crossley (Isla de los Estados)", -54.80444, -64.68417,
        "NW bay of Isla de los Estados; shore search sector", "GeoNames",
    ),
    "bahia_flinders": Landmark(
        "bahia_flinders", "Bahía Flinders (Isla de los Estados)", -54.76667, -64.60000,
        "N bay of Isla de los Estados; shore search sector", "GeoNames",
    ),
    "isla_de_los_estados_e": Landmark(
        "isla_de_los_estados_e", "Isla de los Estados (Cabo San Juan / E coast)", -54.73333, -63.73333,
        "Eastern coast where ARA Diaguita recovered Guaraní wooden crate & hull model (19 Oct)", "Wikipedia GeoData",
    ),
}


@dataclass(frozen=True)
class ArchivalFix:
    key: str
    label: str
    landmark_key: str
    bearing_deg: float       # Nominal reported bearing from landmark (degrees clockwise from N)
    distance_nm: float       # Reported range in nautical miles
    convention_known: str    # "unspecified", "true_explicit"
    timestamp_utc: str
    evidence_type: str       # "radio_position", "oil_slick", "official_memorial"
    source: str
    notes: str


ARCHIVAL_FIXES: tuple[ArchivalFix, ...] = (
    ArchivalFix(
        key="isla_nueva_emergency",
        label="10 nm SW of Isla Nueva",
        landmark_key="isla_nueva_center",
        bearing_deg=225.0,
        distance_nm=10.0,
        convention_known="unspecified",
        timestamp_utc="1958-10-15T06:00Z..11:00Z (est.)",
        evidence_type="radio_position",
        source="Arguindeguy / Histarmar / Fundación Marambio",
        notes="Reported severe gale, damaged aft hatch cover, water entering stern & engine room; seeking shelter at Isla Nueva.",
    ),
    ArchivalFix(
        key="cabo_hall_last_contact",
        label="7 nm S of Cabo Hall",
        landmark_key="cabo_hall",
        bearing_deg=180.0,
        distance_nm=7.0,
        convention_known="unspecified",
        timestamp_utc="1958-10-15T14:35Z (11:35 ART)",
        evidence_type="radio_position",
        source="Arguindeguy / Histarmar / Gaceta Marinera / 500 kHz radio testimony",
        notes="Final truncated radio contact ('7 millas al Sur del Cabo Hall') immediately before permanent radio silence.",
    ),
    ArchivalFix(
        key="oil_slick_cbs_sw",
        label="8 nm SW of Cabo Buen Suceso (active seabed oil upwelling)",
        landmark_key="cabo_buen_suceso",
        bearing_deg=225.0,
        distance_nm=8.0,
        convention_known="unspecified",
        timestamp_utc="1958-10-19..20 (Clarín 21 Oct 1958 / Gaceta Marinera)",
        evidence_type="oil_slick",
        source="Clarín (21 Oct 1958, C.N. Carlos A. Kolungia communiqué) & Gaceta Marinera",
        notes=(
            "Navy aircraft observed active continuous oil upwelling 4-5 days post-sinking "
            "'a sólo ocho millas de la costa sur de Tierra del Fuego, frente al Cabo Hall' "
            "('8 millas al sudoeste del Cabo Buen Suceso'), extending 1 nm east toward Isla de los Estados "
            "while oil continued rising at Point 2."
        ),
    ),
    ArchivalFix(
        key="oil_slick_cbs_220",
        label="8 nm on 220° from Cabo Buen Suceso (transcription test)",
        landmark_key="cabo_buen_suceso",
        bearing_deg=220.0,
        distance_nm=8.0,
        convention_known="unspecified",
        timestamp_utc="1958-10-19T15:00Z (est.)",
        evidence_type="oil_slick",
        source="Histarmar forensic cross-check ('220 y 8 millas')",
        notes="Hypothesis test: whether Histarmar's 'a 220 y a 8 millas' reflects a bearing 220° & range 8 nm vs two separate slicks (8 nm and 220 nm).",
    ),
    ArchivalFix(
        key="bnp_62_919_honors",
        label="6.5 nm Mv. 161° of Cabo Buen Suceso (B.N.P. 62/919)",
        landmark_key="cabo_buen_suceso",
        bearing_deg=161.0,
        distance_nm=6.5,
        convention_known="true_explicit",
        timestamp_utc="1959-01-12 (Official Resolution)",
        evidence_type="official_memorial",
        source="Secretaría de Estado de Marina Resolution B.N.P. 62/919 (12 Jan 1959)",
        notes="Explicit True Bearing ('Mv. 161 del Cabo Buen Suceso, distancia 6,5 millas') designated by the Argentine Navy for five-year memorial honors.",
    ),
)

# 1958 NOAA ISD stations with real October 1958 instrumental observations
ISD_STATIONS_1958 = {
    "ushuaia": {
        "id": "87938099999",
        "name": "Ushuaia (WMO 87938)",
        "lat": -54.800,
        "lon": -68.317,
        "filename": "isd_1958_879380_ushuaia.csv",
    },
    "rio_gallegos": {
        "id": "87926099999",
        "name": "Río Gallegos (WMO 87926)",
        "lat": -51.633,
        "lon": -69.217,
        "filename": "isd_1958_879260_riogallegos.csv",
    },
    "puerto_williams": {
        "id": "85968099999",
        "name": "Puerto Williams / Navarino (WMO 85968)",
        "lat": -54.933,
        "lon": -67.617,
        "filename": "isd_1958_859680_puertowilliams.csv",
    },
    "evangelistas": {
        "id": "85930099999",
        "name": "Islotes Evangelistas (WMO 85930)",
        "lat": -52.400,
        "lon": -75.100,
        "filename": "isd_1958_859300_evangelistas.csv",
    },
}
