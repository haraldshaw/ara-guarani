# ARA *Guaraní* (R-7) · Reconstrucción Forense y Plan Bayesiano de Sonar (15 de octubre de 1958)

El **15 de octubre de 1958**, el buque de salvamento de la Armada Argentina **ARA *Guaraní* (R-7)** —originalmente el remolcador oceánico de vapor **US Army LT-817** (*Design 254*, 45,4 m de eslora, 982 t a plena carga, **417 t de fueloil pesado Bunker C** y apenas **0,60 m de francobordo en popa**)— desapareció con sus **38 tripulantes** al sudeste de Tierra del Fuego mientras brindaba apoyo meteorológico y de salvamento al vuelo sanitario del Douglas DC-4 (*CTA-2*) hacia el Destacamento Naval Melchior en la Antártida.

Sesenta y ocho años después, el pecio continúa sin localizarse. Este repositorio presenta la primera **reconstrucción cuantitativa, abierta y reproducible** del naufragio —inspirada en el rigor verificable de [byrohan/Vetamore](https://github.com/byrohan/Vetamore)— cruzando **18 datasets científicos públicos** (sellados con SHA-256 en [results/sources.sha256](results/sources.sha256)) con evidencia documental primaria de octubre de 1958.

> **Alcance honesto:** a diferencia del caso *SS Vedamore* (donde el catálogo público irlandés INFOMAR ya contenía un eco multihaz de 140 m sin identificar), en el corredor prioritario del *ARA Guaraní* el fondo marino más probable **aún no cuenta con batimetría multihaz pública de alta resolución**. Este estudio **no afirma haber hallado el pecio**, sino que resuelve cuatro incógnitas clave del registro histórico, cuantifica la distribución bayesiana del casco sin circularidad y entrega un **plan de búsqueda por sonar AUV/MBES listo para expedición** (`GeoJSON`, `GPX` y [mapa táctico interactivo en vivo](https://haraldshaw.github.io/ara-guarani/)).

---

## Hallazgos Principales

1. **Confirmación de marcaciones verdaderas (y falsación batimétrica del rumbo magnético):** modelando la declinación geomagnética del 15/10/1958 con **NOAA IGRF-14** (verificada por dos implementaciones independientes con diferencia `0,0000°`: `+13,84°E` a `+14,78°E`), aplicar rumbo magnético proyecta el primer reporte de emergencia (*10 mn SW de Isla Nueva*) sobre un bajo de **2,72 m** (menor al calado de **4,80 m** del buque), mientras que en marcación verdadera cae en **68,95 m** navegables. En Cabo Hall, las marcaciones verdaderas reducen en **43,5%** la brecha entre la última transmisión radial (*7 mn S de Cabo Hall*) y la mancha de aceite aérea (*8 mn SW de Cabo Buen Suceso*), convergiendo a **3,23 km** (o **2,51 km** usando `220°`).
2. **Temporal instrumental real de 1958 + marea astronómica de sicigia:** recuperamos los partes sinópticos cada 6 horas reales de 1958 de **Ushuaia (WMO 87938: `70,0 kn` del SW `230°`, `982,2 hPa`)** y **Río Gallegos (WMO 87926: `60,1 kn` del SW `230°`, `998,9 hPa`)** a las `18:00Z` del 15/10/1958. El gradiente barométrico medido (`16,7 hPa / 352,5 km`) implica un viento geostrófico de **64,4 kn**, demostrando que el reanálisis pre-satelital **ERA5** (`30,9 kn` en ventana) subestimó el temporal en **2,08×**. Al mismo tiempo, un ajuste armónico sobre **183.263 horas** del mareógrafo de Ushuaia (**UHSLC 600**, $R^2 = 0,843$) reconstruye que el 15/10/1958 —en **99,1% de sicigia**, +2,74 días tras el eclipse solar total del 12/10/1958— el nivel astronómico en Ushuaia se hallaba en **bajante rápida (`-26,5 cm/h` hacia `-88,7 cm`)** a las `14:35Z` (`11:35 ART`, último mensaje) e invirtió a **creciente (`+30,1 cm/h`)** a las `18:00Z`. Como el desfase hidráulico exacto entre Ushuaia y el Estrecho de Le Maire no está medido en datos públicos de 1958, la deriva marginaliza la fase mareal local (`U(0, 2π)`), mientras el cálculo idealizado de empinamiento por corriente opuesta de bajante da **`1,15×`** (`Hs ≈ 9,4 → 10,1 m`) en la plataforma de Cabo Hall (`0,75 m/s`) y hasta **`1,36×`** (`Hs ≈ 9,4 → 11,0 m`) en la garganta del Estrecho de Le Maire (`1,75 m/s`).
3. **Resolución del enigma de las "220 millas" y validación de afloramiento activo de Bunker C:** en **12.000 parcelas simuladas** de Bunker C (4.000 por escala de viento; **`70,1%–82,1%`** vara en costa —mayormente Isla de los Estados— y las restantes flotantes dan mediana `144,1 mn` / máx. `189,5 mn` bajo tormenta calibrada `2,08×`, con máximo global `191,5 mn` en ERA5 `1,0×`) y en **34 boyas satelitales reales NOAA GDP con trayectoria completa a 96 h** (de 35 que cruzaron a `< 45 km` del corredor; `98,3 mn` mediana en 96 h; **85%** pasando a `< 35 km` de Isla de los Estados), **0,0%** alcanza `220 mn` en 96 h. En paralelo, la portada contemporánea de ***Clarín* (21 de octubre de 1958, Año XIV Nº 4653)** cita el comunicado oficial del Subsecretario de Marina **C.N. Carlos A. Kolungia** confirmando **afloramiento continuo de petróleo desde el fondo** *"a sólo ocho millas de la costa sur de Tierra del Fuego, frente al Cabo Hall"*, sin mención alguna a 220 millas — evidenciando que la frase posterior de Histarmar (*"El 10 [sic] de octubre... a 220 y a 8 millas de Cabo Buen Suceso"*) fundió la marcación **`220°` (SW)** con la distancia **`8 mn`**. Además, el fueloil pesado **Bunker C** (417 t a bordo) retiene **62,9%** de masa superficial a 96 h en agua a `6,5 °C` (mousse `1,96×`), frente a **0,0%** de un diésel MGO liviano.
4. **Posterior bayesiano sin circularidad y validación independiente de B.N.P. 62/919:** combinando únicamente deriva hidrodinámica del buque (12.000 trayectorias en 3 regímenes + descenso terminal), afloramiento de Bunker C (`8 mn SW CBS`), varamiento de restos en Isla de los Estados (**66,8%** de restos de madera desde la plataforma alcanza la isla y **35,8%** su costa oriental, consistente con el cajón y modelo de casco hallados por el *ARA Diaguita* el 19/10) y máscara batimétrica GMRT —**excluyendo deliberadamente la Resolución B.N.P. 62/919 de 1959**— el posterior consenso (**Escenario C**) alcanza su máximo (**MAP**) en **`-55,0518°, -65,5481°` (`219 m`, pendiente `1,2°`)**, con **90,3%** de probabilidad en profundidades `< 500 m` (`33,3%` en `< 200 m` y `57,0%` en `200–500 m`). La posición oficial de honores (**B.N.P. 62/919, *Mv. 161°, 6,5 mn de Cabo Buen Suceso***) cae de forma independiente dentro del contorno **56,1% HPD** del consenso y a apenas **2,76 km** del MAP del escenario de deriva/navegación averiada de 0,5–5 h (**Escenario B**, `12,7% HPD`).
5. **Auditoría batimétrica cruzada (GMRT v4.3 + IBCSO v2) y plan de sonar de 48 horas:** en **GMRT v4.3**, el corredor prioritario (`-55,25°..-54,94°S, -65,95°..-65,05°W`) presenta **0,00%** de cobertura multihaz en `0–200 m` y **0,48%** en `0–500 m` (`99,16%` de la zona 90% HPD sin multihaz GMRT). Al cruzarlo exactamente sobre el **mismo corredor** con **IBCSO v2** (Dorschel et al. 2022, respetando la convención GeoTIFF `RasterPixelIsArea` y ponderación exacta de área de solapamiento en [results/ibcso_v2_fixes.csv](results/ibcso_v2_fixes.csv) y [results/ibcso_v2_boxes.csv](results/ibcso_v2_boxes.csv)), verificamos pasadas multihaz parciales (`2,2%` en `0–200 m`, `16,5%` en `200–500 m` y `8,9%` en `0–500 m`, incluyendo **18,3%** de `Tier 1B` cubierto por *RV Polarstern* PS97 y `1,0%` de `Tier 1A` / `2,2%` de `Tier 3` por GAP98) y cobertura de ecosonda pesquera gruesa `Olex.xyz` (`61,7%` en `0–200 m`, ~500–1000 m de grilla, que cruza `8 mn SW CBS`, el MAP y los centros de `Tier 1A–3`, llegando al `94,7%` en `Tier 2`), mientras **`7 mn S Cabo Hall`, `B.N.P. 62/919` y el `48,0%` de `Tier 1A` permanecen `TID=41` (interpolados sin sondaje directo)**. Cuatro cajas rectangulares prioritarias sobre plataforma lisa (`Tier 1A–3`, `84,9 km²`, `106–340 m`, `0,0%` multihaz GMRT) capturan **33,7% POC / 30,4% POS en 47,7 horas** de sonar lateral AUV de 300 m (o **12,1 horas** de multihaz de casco).

---

## 1. Geodesia, declinación magnética de 1958 y convergencia documental

![Auditoría geodésica y falsación magnética IGRF-14 de 1958](figures/01-geodesy-convergences.png)

Las comparaciones completas entre convenciones (verdadero vs magnético 1958 × milla náutica vs estatuta) y la cinemática del tramo *Isla Nueva → Cabo Hall* (`45,38 mn` rumbo `068,4°T`, factible en `4,3–9,1 h` corriendo con viento y corriente del SW) se encuentran en [results/convergence_audit.csv](results/convergence_audit.csv), [results/declination_1958.csv](results/declination_1958.csv) y [results/transit_kinematics.csv](results/transit_kinematics.csv).

---

## 2. El temporal del 15 de octubre de 1958 y la marea de sicigia

![Observaciones instrumentales de 1958 vs ERA5, presión y marea de sicigia](figures/02-october-1958-storm.png)

La tabla comparativa completa de estaciones NOAA ISD 1958 frente a ERA5 y la curva determinista de marea de Ushuaia (UHSLC 600) están en [results/storm_1958_obs_vs_era5.csv](results/storm_1958_obs_vs_era5.csv) y [results/ushuaia_tide_hindcast_1958.csv](results/ushuaia_tide_hindcast_1958.csv).

---

## 3. Corrientes reales NOAA GDP, intemperización de Bunker C y falsación de "220 mn"

![Corrientes NOAA GDP, 34 boyas reales, deriva Bunker C a 96 h e intemperización](figures/03-currents-drifters-oil.png)

Los resultados completos por régimen de viento y las 34 trayectorias reales de boyas satelitales figuran en [results/oil_96hr_falsification.csv](results/oil_96hr_falsification.csv), [results/oil_weathering_curve.csv](results/oil_weathering_curve.csv) y [results/drifter_validation.csv](results/drifter_validation.csv).

---

## 4. Mapa probabilístico bayesiano multi-evidencia (sin circularidad)

![Distribución posterior bayesiana multi-escenario sobre batimetría GMRT](figures/04-bayesian-wreck-map.png)

| Escenario / Ablación | MAP (Lat, Lon) | Prof. MAP | Área 50% / 90% HPD | Prob. `< 500 m` | Dist. a `7 mn S CH` | Posición `B.N.P. 62/919` |
|---|---|---:|---:|---:|---:|---:|
| **C · Consenso (Independiente)** | `-55,052°, -65,548°` | **219 m** | `137,5 / 574,1 km²` | **90,3%** | `1,39 km` | **56,1% HPD** |
| A · Hundimiento rápido (`0–1,5 h`) | `-55,055°, -65,548°` | 225 m | `62,9 / 218,7 km²` | 96,9% | `1,11 km` | 93,3% HPD |
| B · Deriva/navegación averiada (`0,5–5 h`) | `-55,027°, -65,366°` | 427 m | `207,0 / 604,7 km²` | 81,9% | `12,79 km` | **12,7% HPD (`2,76 km`)** |
| D · Consenso + prior `B.N.P. 62/919` | `-55,041°, -65,375°` | 450 m | `114,9 / 433,3 km²` | 82,3% | `11,81 km` | 11,5% HPD |

Ver las 10 filas completas de sensibilidad en [results/sensitivity_matrix.csv](results/sensitivity_matrix.csv).

---

## 5. Auditoría batimétrica multihaz y plan prioritario de sonar

![Batimetría sombreada GMRT, cobertura multihaz pública y cajas prioritarias Tier 1A–3](figures/05-bathymetry-sonar-plan.png)

| Prioridad | Centro (WGS84) | Profundidad (mín–med–máx) | Pendiente med. | Área | POC | POD | **POS** | Horas AUV (`300 m`) | Horas MBES buque | Multihaz GMRT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier 1A** | `-55,0546°, -65,5411°` | `177 – 229 – 287 m` | `1,2°` | `21,2 km²` | `12,3%` | `0,90` | **11,1%** | `11,9 h` | `2,6 h` | `0,0%` |
| **Tier 1B** | `-55,0505°, -65,4687°` | `165 – 255 – 340 m` | `1,5°` | `21,2 km²` | `8,8%` | `0,90` | **7,9%** | `11,9 h` | `2,4 h` | `0,0%` |
| **Tier 2** | `-55,0191°, -65,5411°` | `106 – 139 – 198 m` | `1,2°` | `21,2 km²` | `6,4%` | `0,90` | **5,8%** | `11,9 h` | `4,2 h` | `0,0%` |
| **Tier 3** | `-55,0559°, -65,6136°` | `135 – 207 – 257 m` | `1,1°` | `21,2 km²` | `6,2%` | `0,90` | **5,6%** | `11,9 h` | `2,9 h` | `0,0%` |
| **TOTAL** | Plataforma Cabo Hall–CBS | `106 – 340 m` | `1,1°–1,5°` | **`84,9 km²`** | **`33,7%`** | **`0,90`** | **`30,4%`** | **`47,7 h`** | **`12,1 h`** | **`0,0%`** |

- **Entregables operativos:** [priority_sonar_boxes.csv](results/priority_sonar_boxes.csv) · [priority_sonar_boxes.geojson](results/priority_sonar_boxes.geojson) · [survey_tracks_tier1.geojson](results/survey_tracks_tier1.geojson) (49 líneas paralelas a isobatas espaciadas 240 m) · [survey_waypoints_tier1.gpx](results/survey_waypoints_tier1.gpx) · [mapa táctico interactivo en vivo](https://haraldshaw.github.io/ara-guarani/) ([tactical_map.html](results/tactical_map.html) local, con capas conmutables).

---

## 6. Curva óptima de asignación de búsqueda (Koopman–Stone) y sensibilidad

![Curva óptima Koopman–Stone de POS vs horas de sonar y matriz de 10 ablaciones](figures/06-sensitivity-search-curve.png)

A través de las 10 ablaciones estructurales (viento ERA5 sin escalar `1,0×`, viento extremo `2,5×`, marcación magnética 1958, ángulo de mancha `220°` vs `225°`, remoción del término de afloramiento o de restos en Isla de los Estados), el núcleo óptimo sobre la plataforma exterior (`~183–249 m`, `-65,59°` a `-65,48°W`) permanece estable, mientras que el desplazamiento hacia el talud superior (`427–450 m`, `-65,37°W`) depende específicamente de si el buque sobrevivió a flote 0,5–5 horas tras las 11:35 ART.

---

## Reproducir el análisis

Requisitos: Python `>= 3.11` (probado en Python `3.13.18`) y **~57 MB (`54,3 MiB`)** libres para los 18 datasets públicos descargados en `cache/` (ignorado por git; `fetch.py` y `run.py` verifican estrictamente los hashes SHA-256 contra [results/sources.sha256](results/sources.sha256)).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/fetch.py
.venv/bin/python -m pytest analysis/ -v
.venv/bin/python analysis/run.py
```

En **NixOS** (donde las ruedas precompiladas de NumPy/SciPy/Pillow requieren `libstdc++.so.6` y `libz.so.1` en `LD_LIBRARY_PATH`), crear el entorno y usar el lanzador portable incluido:

```bash
python3 -m venv .venv
./scripts/py.sh -m pip install -r requirements.txt
./scripts/py.sh analysis/fetch.py
./scripts/py.sh -m pytest analysis/ -v
./scripts/py.sh analysis/run.py
```

---

## Próximos pasos prácticos y limitaciones

Ver [analysis/README.md](analysis/README.md) para la documentación metodológica completa, el análisis honesto de limitaciones (error batimétrico de GMRT frente a sondajes históricos, ausencia de mareogramas horarios digitales de 1958, incertidumbre en fase exacta de corriente en el Estrecho de Le Maire y falta de consulta directa al sumario original) y las **pistas accionables de costo cero** previas a una campaña oceánica (enganchaderos pesqueros `Olex` en Ushuaia/Puerto Madryn sobre la plataforma de `0–200 m`, grilla procesada *RV Polarstern* PS97 en AWI, cartas SHN `AR30419A` y legajo 1958 en el DEHN).

---

*En memoria de los 38 tripulantes del buque de salvamento ARA Guaraní (R-7), desaparecidos en cumplimiento del deber el 15 de octubre de 1958.*

*Fuentes públicas: NOAA/IAGA IGRF-14 · NOAA Global Hourly ISD 1958 · ECMWF ERA5 (Open-Meteo Archive) · NOAA AOML Global Drifter Program · UHSLC Station 600 (Ushuaia) · GMRT v4.3 (Lamont-Doherty / MGDS) · IBCSO v2 (AWI / PANGAEA 937574) · Archivo histórico: Clarín (21/10/1958), C.N. Pablo Arguindeguy / Histarmar, Gaceta Marinera (B.N.P. 62/919), Fundación Marambio y C.N. Jorge Irigoin.*

*Licencia: código bajo MIT y figuras/entregables derivados bajo CC BY 4.0 — ver [LICENSE](LICENSE).*
