# Metodología y Reproducibilidad · ARA *Guaraní* (R-7, 1958)

Este documento detalla cada etapa computacional del pipeline ([run.py](run.py)), las 18 fuentes públicas verificadas con SHA-256 en [sources.sha256](../results/sources.sha256), los **54 tests automatizados** y las limitaciones candidamente reportadas.

## Ejecución reproducible

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/fetch.py
.venv/bin/python -m pytest analysis/ -v
.venv/bin/python analysis/run.py
```

En NixOS, crear `.venv` y sustituir `.venv/bin/python` por `./scripts/py.sh` (que resuelve `libstdc++.so.6` y `libz.so.1` desde las salidas canónicas `gcc`/`zlib` de `/nix/store`). Para reutilizar una caché descargada previamente, definir `GUARANI_CACHE=/ruta/absoluta/cache`.

- **Verificación fail-closed de SHA-256:** tanto `fetch.py` como `run.py` verifican todos los archivos de `cache/` contra [sources.sha256](../results/sources.sha256) (exigiendo manifiesto íntegro y no truncado) y abortan ante cualquier alteración, manifiesto faltante/incompleto o página HTML de error. `fetch.py` elimina claves volátiles de servidor (`generationtime_ms` en ERA5) y acota temporalmente las consultas ERDDAP (`<= 2025-06-30`) para garantizar hashes deterministas *(nota: `uhslc_h600a_ushuaia.csv` proviene de un archivo Research Quality vivo de UHSLC; si UHSLC agrega años posteriores a 2024 en el futuro, usar `--refresh-manifest` para actualizar el sello)*.
- **No ejecutar con `python -O`:** `run.py` exige `assert` habilitados (`__debug__ == True`) para validar los invariantes científicos publicados.
- **Descarga total:** **~57 MB (`54,3 MiB`)** distribuidos en 18 archivos públicos en `cache/` (sin claves API ni paywalls).
- **Tiempo de ejecución:** ~20–35 s completos en CPU con la caché poblada; suite de **54 tests** en ~20–30 s.

---

## Módulos del pipeline

### 1. Catálogo documental y adquisición ([data_catalog.py](data_catalog.py), [fetch.py](fetch.py))
- **Especificaciones del buque (`US Army Design 254 / LT-817`, gemelo *ARA Charrúa* ex-`LT-224`):** eslora `45,42 m` (`149 ft`), manga `10,20 m`, puntal `5,40 m`, calado `4,80 m`, francobordo en popa `~0,60 m`, desplazamiento `574 t` estándar / `982 t` plena carga, 2 calderas acuotubulares *Babcock & Wilcox* a fueloil pesado (`417 t` de capacidad, `42,5%` del desplazamiento) y máquina de vapor *Skinner Uniflow* de `1.200 ihp`.
- **Evidencia primaria incorporada:**
  - Primer reporte de emergencia: `10 mn SW de Isla Nueva` (avería en tapa de escotilla, entrada de agua en popa y máquinas).
  - Última transmisión trunca (`11:35 ART` / `14:35 UTC`, 15/10/1958, frecuencia 500 kHz): `7 mn S de Cabo Hall`.
  - Avistamiento aéreo de petróleo (19–20/10/1958): *Gaceta Marinera* (`8 mn SW de Cabo Buen Suceso`) y comunicado del Subsecretario de Marina C.N. Carlos A. Kolungia en *Clarín* (21/10/1958, portada Nº 4653), confirmando afloramiento continuo desde el fondo *"a sólo ocho millas de la costa sur de Tierra del Fuego, frente al Cabo Hall"* con una estela de 1 mn hacia el este.
  - Vestigios flotantes recuperados por el *ARA Diaguita* (19/10/1958) en la costa oriental de Isla de los Estados (cajón rotulado *Guaraní* y modelo de casco en madera).
  - Resolución B.N.P. 62/919 (12/01/1959): `Mv. 161° del Cabo Buen Suceso, distancia 6,5 millas` (retenida fuera del posterior consenso para evitar circularidad).

### 2. Geodesia elipsoidal y geomagnetismo de 1958 ([geodesy.py](geodesy.py))
- Proyecciones geodésicas exactas en elipsoide **WGS84** (`pyproj.Geod`) y métrica local **UTM Zona 20S (`EPSG:32720`)**.
- Declinación magnética del `1958-10-15` calculada por dos métodos independientes sobre **NOAA IGRF-14** (interpolando épocas `1955.0` y `1960.0`): `ppigrf.igrf` y gradiente numérico directo del potencial escalar armónico esférico de Schmidt (grados 1..10). Ambos coinciden a `0,0000°` en los 5 puntos de referencia (`+12,56°E` a `+15,83°E`).
- Auditoría sistemática de 4 convenciones (`True` vs `1958 Magnetic` × `Nautical` vs `Statute mile`) más chequeo batimétrico: en `10 mn SW de Isla Nueva`, el rumbo magnético (`+14,78°E`) sitúa al buque en `2,72 m` de profundidad (`< 4,80 m` de calado), refutando la hipótesis magnética de manera independiente.

### 3. Meteorología de 1958, corrientes NOAA GDP, oleaje y marea ([metocean.py](metocean.py))
- **Registros instrumentales de octubre 1958 (NOAA Global Hourly ISD en AWS S3):** Ushuaia (`87938`), Río Gallegos (`87926`), Puerto Williams (`85968`) e Islotes Evangelistas (`85930`). A las `1958-10-15T18:00Z`, la diferencia meridional de presión Ushuaia (`982,2 hPa`) – Río Gallegos (`998,9 hPa`) sobre `352,5 km` implica un viento geostrófico de `33,11 m/s` (**`64,4 kn`**), encuadrando exactamente los vientos observados (`70,0 kn` y `60,1 kn` del `230°` SW).
- **Sesgo de ERA5 pre-satelital (`era5_1958_oct13_21.json`, 39 puntos horarios):** el pico ERA5 costa afuera de Cabo Hall en la ventana `Oct 15 12Z – Oct 16 06Z` es `30,9 kn` → sesgo medido `era5_mesoscale_ratio = 2,08×` *(una inspección exploratoria externa fuera de este pipeline sobre el archivo mensual ICOADS R3.1.0 de octubre de 1958 registró `0` observaciones marinas en el cuadrante austral durante el 13–21/10/1958, consistente con la falta de asimilación marina)*. Se modela con amplificación frontal gaussiana centrada en `18:00Z` y se abla explícitamente (`1,0×`, `2,08×`, `2,5×`).
- **Corrientes y dispersión empírica (NOAA AOML GDP):** medias climatológicas de octubre (`U, V, SST, eU, eV`) y varianza turbulenta (`Up2bar, Vp2bar`), completadas sobre la plataforma costera mediante llenado por vecino oceánico válido más cercano (`distance_transform_edt`), más validación directa sobre **34 boyas satelitales reales** con trayectoria completa a 96 h (de 35 que cruzaron a `< 45 km` de Cabo Hall–Buen Suceso; `98,3 mn` mediana en 96 h rumbo `063,7°`; `85%` a `< 35 km` de Isla de los Estados; `74%` hacia el NE por la Corriente de Malvinas).
- **Marea de sicigia y hindcast armónico determinista (UHSLC 600 Ushuaia):** ajuste por mínimos cuadrados de 9 constituyentes (`M2, S2, N2, K2, K1, O1, P1, Q1, M4`) sobre `183.263` observaciones horarias (`1996–2024`, $R^2 = 0,843$, RMSE `19,4 cm`). Demuestra que el 15/10/1958 (apenas `+2,74 días` tras el eclipse solar total del 12/10/1958, factor sicigia `0,991`) estaba en **bajante rápida (`-26,5 cm/h`)** a las `14:35Z` y giró a **creciente (`+30,1 cm/h`)** a las `18:00Z`. En el modelo de deriva se marginaliza uniformemente la fase mareal local del Estrecho de Le Maire (`phase_offset_rad ~ U(0, 2π)`) por la diferencia de desfase entre Ushuaia y el estrecho.

### 4. Deriva hidrodinámica acoplada y síntesis bayesiana ([drift.py](drift.py), [bayesian.py](bayesian.py))
- Integración RK2 vectorizada (`dt = 0,25 h`) con turbulencia correlacionada AR(1) ($T_L = 6\text{ h}$) calibrada a `eddy_sigma` real de NOAA GDP, deriva de Stokes (`1,5%` del viento), deflexión de Ekman **15° a la izquierda** en el Hemisferio Sur para petróleo superficial, abatimiento de remolcador averiado (*Breivik & Allen 2008*), descenso vertical terminal del casco inundado (`3,5–5,5 m/s`) y verificación de varadura costera (`< 5,0 m` en GMRT).
- Cuatro simuladores dedicados: (1) deriva del buque en 3 regímenes (`12.000` partículas), (2) afloramiento de Bunker C desde el lecho marino (`w_rise = 0,10 m/s` + 1–8 h de deriva superficial), (3) falsación de deriva superficial a 96 h (`4.000` partículas × 3 escalas de viento vs `220 mn` y boyas reales), (4) varamiento de restos de madera en Isla de los Estados (`66,8%` total, `35,8%` costa oriental desde la plataforma).
- **Anti-circularidad:** `scenario_C_consensus` no ingiere `B.N.P. 62/919` (`test_bayesian_posteriors_normalization_ocean_mask_and_anticircularity` verifica matemáticamente esta independencia).

### 5. Batimetría GMRT + IBCSO v2 y asignación óptima de sonar ([bathymetry.py](bathymetry.py), [sonar_plan.py](sonar_plan.py))
- Lectura nativa NetCDF-3 (`scipy.io.netcdf_file`) de GMRT v4.3 regional (`280 m`), prioritaria (`35 m`) y amplia (`1,16 km`), con verificación explícita de orientación de filas y filtrado del derrame costero SRTM en `topo-mask` (`z < -15 m`).
- Escaneo de anomalías de relieve (`scan_multibeam_anomalies`) en la fracción ya mapeada por multihaz GMRT (`11,76%` del corredor, casi todo `> 1000 m`): 0 candidatos compatibles con el casco dentro de la plataforma/talud prioritario; prueba sintética adversaria verifica recuperación exacta de un casco simulado de `6,5 m` con 0 falsos positivos en bordes de barrido o paredes de cañón de `25°`.
- Auditoría cruzada **IBCSO v2 (`ibcso_v2_tid.tif`, `ibcso_v2_rid.tif`)** evaluada sobre el mismo corredor prioritario que GMRT v4.3 (`-55,25°..-54,94°S, -65,95°..-65,05°W`) y respetando `GTRasterTypeGeoKey = 1` (`RasterPixelIsArea`, indexación `floor()`, centros de píxel `+0,5` y ponderación exacta por fracción de área de solapamiento por caja): cuantifica `2,2%` multihaz (`13` píxeles de *Polarstern* PS97 y `1` de GAP98), `4,8%` monohaz y `61,7%` grilla pesquera gruesa `Olex.xyz` en `0–200 m` (`16,5%` multihaz en `200–500 m`; `8,9%` multihaz en `0–500 m`), junto con la composición exacta ponderada por área en [ibcso_v2_boxes.csv](../results/ibcso_v2_boxes.csv) (`Tier 1A`: `48,0%` interpolado `TID=41`, `43,6%` Olex, `7,3%` monohaz, `1,0%` GAP98 MB; `Tier 1B`: `18,3%` *Polarstern* PS97 MB, `54,0%` Olex, `3,8%` monohaz, `23,9%` `TID=41`; `Tier 2`: `94,7%` Olex, `1,3%` monohaz, `4,1%` `TID=41`; `Tier 3`: `56,1%` Olex, `41,7%` `TID=41`, `2,2%` GAP98 MB) y por hito en [ibcso_v2_fixes.csv](../results/ibcso_v2_fixes.csv) (`7 mn S Cabo Hall` y `B.N.P. 62/919` permanecen `TID=41`; `8 mn SW CBS` cae en `Olex.xyz` y `8 mn 220° CBS` en monohaz `RID=10752`).
- Optimizador **Koopman–Stone** (`sonar_plan.py`): ordena celdas por ganancia marginal `POS / horas`, extrae 4 cajas rectangulares no superpuestas (`Tier 1A–3`) mediante tablas de áreas sumadas 2D exactas, genera 49 líneas de barrido paralelas a las isobatas (verificadas perpendiculares al gradiente batimétrico a `< 0,5°`) y exporta GeoJSON RFC 7946 + GPX 1.1.

---

## Limitaciones candidamente reportadas

1. **Incertidumbre batimétrica en zona sin multihaz:** GMRT v4.3 rellena la plataforma no mapeada con interpolación satelital/regional. *(Una comparación exploratoria externa —no re-ejecutada por `run.py`— contra 258 sondajes históricos de buques NOAA NCEI en el corredor midió un RMSE de ~36 m, con diferencias locales superiores a 100 m cerca del borde del cañón.)* Las profundidades reportadas para las cajas `Tier 1A–3` deben tratarse como estimaciones operativas sujetas a verificación con batimetría SHN (`AR30419A`) o relevamiento in situ.
2. **Ausencia de mareograma horario digital de 1958:** el hindcast armónico de UHSLC 600 reconstruye exactamente la **marea astronómica** de Ushuaia en octubre 1958, pero no mide la **onda de tormenta meteorológica** (estimable por barómetro inverso en `+31 cm` a `982,2 hPa`, más apilamiento por viento SW) ni el desfase hidráulico exacto dentro del Estrecho de Le Maire (por ello la deriva marginaliza la fase local).
3. **Incertidumbre histórica no publicada:** este estudio trabaja únicamente con fuentes abiertas. Las horas exactas del mensaje de *Isla Nueva*, las coordenadas exactas de los puntos 1 y 2 del comunicado de Kolungia (página 9 de *Clarín* del 21/10/1958), eventuales marcaciones radiogoniométricas y la caleta exacta del hallazgo del *ARA Diaguita* podrían constar en el **Sumario Administrativo de 1958** en el Archivo General de la Armada / DEHN.
4. **Cobertura privada / no integrada:** los archivos crudos del *RV Polarstern* PS97 (`hs.pangaea.de`) no estaban accesibles durante la captura (HTTP 503) y el SHN/CONICET puede poseer levantamientos multihaz no subidos a GMRT/IBCSO.

## Pistas de investigación inmediatas (costo cero antes de campaña oceánica)

1. **Enganchaderos pesqueros `Olex` (Ushuaia / Puerto Madryn):** IBCSO v2 demuestra que buques comerciales operan activamente sobre el `61,7%` de la plataforma de `0–200 m` del corredor prioritario (incluyendo el `44%` de `Tier 1A`, `54%` de `Tier 1B`, `95%` de `Tier 2` y `56%` de `Tier 3`). Consultar registros locales de enganches de redes en la zona `-55,00°..-55,08°S, -65,65°..-65,40°W` podría señalar directamente un casco de 45 m.
2. **Archivo histórico:** consultar el Sumario de 1958 en el **DEHN (Armada Argentina)**, la página 9 de ***Clarín* del 21/10/1958** (Hemeroteca Nacional) y los libros de guardia de las fragatas chilenas ***Covadonga* e *Iquique*** (Archivo Histórico Naval, Valparaíso).
3. **Datos hidrográficos institucionales:** solicitar al **SHN** las celdas ENC `AR30419A`/`AR304180`, eventuales pasadas multihaz no públicas del *ARA Austral* / *ARA Puerto Deseado* y los mareogramas en papel de Ushuaia I (PSMSL 874) y Melchior (PSMSL 900) de octubre de 1958; y al **AWI** la grilla procesada de *RV Polarstern* PS97 (febrero 2016), que ya cubre el **18,3% de `Tier 1B`**.
