# Variables de Entorno del Sistema (Ultra Backend, Engine GPU y Frontend)

Este documento detalla todas las variables de entorno configurables en el proyecto, clasificadas por subsistema, indicando sus valores por defecto, comportamiento y casos de uso recomendados.

---

## 1. Datos del IGN y disco

| Variable | Por defecto | Descripción |
| :--- | :--- | :--- |
| `IGN_DOWNLOAD_CONCURRENCY` | `16` | Descargas simultáneas al IGN. |
| `ULTRA_JOB_DIR` | `.cache/ultra-jobs` | Carpeta de resultados. Uno de 30 km ocupa unos 1,6 GB. |
| `ULTRA_KEEP_GB` | `15` | Espacio máximo para resultados. Al superarlo se borran los más antiguos. |

Los bloques descargados se guardan en `.cache/ign-blocks` y no caducan. Los de
un radio de 30 km ocupan unos 220 MB.

## 2. Motor de cálculo

| Variable | Por defecto | Descripción |
| :--- | :--- | :--- |
| `ULTRA_ENGINE` | `auto` | `auto` usa las GPU si las hay y si no la CPU. `cpu` y `gpu` lo fijan (`gpu` recurre a la CPU si no encuentra ninguna). |
| `ULTRA_OPENCL_DEVICES` | todas las GPU dedicadas | Qué tarjetas usar: índices (`1,2`), partes del nombre (`RTX 3060`), `all_gpu` o `all_devices`. Sirve, por ejemplo, para dejar libre la que mueve el escritorio. |
| `ULTRA_PRECISION` | FP64 si la GPU lo admite | `fp32` calcula en precisión simple: apenas gana velocidad y difiere en décimas de dB. |
| `ULTRA_TILE_TIMEOUT_S` | `900` | Tiempo máximo sin respuesta del motor. |
| `ULTRA_CLI`, `ULTRA_OPENCL_CLI`, `ULTRA_OPENCL_KERNEL` | detectados | Rutas de los ejecutables y del kernel. |
| `ULTRA_CL_CACHE_DIR` | `.cache/opencl` | Kernels ya compilados. |

## 3. API

| Variable | Por defecto | Descripción |
| :--- | :--- | :--- |
| `ULTRA_API_PREFIX` | `/ultra-api` | Prefijo de las rutas. |
| `ULTRA_MAX_RADIUS_KM` | `50` | Radio máximo que admite la API (la web ofrece hasta 30). |

---

## 4. Frontend / Aplicación Web

Variables evaluadas durante la compilación o ejecución del cliente web con Vite:

| Variable | Valor por defecto | Tipo | Descripción |
| :--- | :--- | :--- | :--- |
| `VITE_STADIA_API_KEY` | `""` | Cadena (clave de API) | Clave opcional de Stadia Maps para cargar la capa base de relieve "Terrain" (Stamen shaded-relief). No requerida en `localhost`. |
