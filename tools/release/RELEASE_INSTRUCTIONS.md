# 🚀 EROTICA Release Instructions

> **Nota (2026-08-04).** Este documento se escribió como el recorrido del release **v0.0.1**.
> La última versión **publicada** es **v0.1.0**: etiquetada, publicada en
> [PyPI](https://pypi.org/project/erotica/) y archivada en Zenodo
> ([`10.5281/zenodo.21769959`](https://doi.org/10.5281/zenodo.21769959)). Los pasos siguen
> siendo válidos como guía general, pero **sustituye `0.0.1` por la versión que estés
> lanzando** en cada comando.
>
> Los nombres de los artefactos también estaban equivocados: decían
> `cosmic_cluster_analysis-*`, un nombre de distribución que dejó de existir con el cambio
> COSMIC → EROTICA del 2026-07-21, de modo que ningún archivo listado aquí se generaba.
> Verificado contra los artefactos reales publicados en PyPI: `erotica-0.1.0.tar.gz` y
> `erotica-0.1.0-py3-none-any.whl`.
>
> **Nota de procedimiento (añadida 2026-09-22, vale para cualquier versión futura).**
> Prepara el release como GitHub Release **`draft`**, nunca publicado directamente:
> publicarlo dispara el job `pypi` de `publish.yml` Y el webhook de Zenodo a la vez —
> los dos irreversibles, y PyPI nunca deja resubir un nombre de archivo ya publicado ni
> borrado. Ensaya primero en TestPyPI (`gh workflow run publish.yml -f target=testpypi`);
> el tag y el borrador pueden existir con normalidad sin que ninguno de los dos dispare
> nada. `gh release edit <tag> --draft=false` (o publicarlo desde la UI) es la única
> acción que falta, y es deliberadamente manual, para quien decida publicar de verdad.
>
> **Prefiere `tools/release/release.sh`**, que deriva la versión desde `pyproject.toml` en vez
> de tenerla escrita a mano, y comprueba que `CITATION.cff` coincida.

## AI-usage disclosure: fijar los conteos al commit del release (añadido 2026-10-26)

Un commit no puede declarar conteos que lo incluyan a él mismo, y el merge que lo lleva a `dev`
vuelve a mover el total. Por eso el párrafo de `paper/paper.md` («AI usage disclosure», «Tools and
versions») se fija al **padre** del commit que lo escribe, con la plantilla «As of commit `<sha>`»:

1. Con todo lo demás del release ya en la rama (versión, CHANGELOG, CITATION), anota el sha del
   último commit: `PADRE=$(git rev-parse HEAD)`.
2. `python tools/release/ai_disclosure_counts.py --tag $PADRE --paragraph` y pega el resultado en
   el párrafo, reemplazando el anterior y borrando el comentario `TODO(v0.3.0)` de encima.
3. `python tools/release/ai_disclosure_counts.py --tag $PADRE --check paper/paper.md` debe dar `OK`.
4. Commitea sólo ese cambio y pon el tag en ese commit o en un descendiente: el párrafo describe la
   historia hasta `$PADRE`, que el tag contiene.

Si aparece un commit sin trailer después de 2026-07-26 que no es un merge, `--check` falla: o lo
declara el autor en `tools/release/ai_assisted_without_trailer.txt` (con la fecha de su
declaración), o el texto cambia. Recuenta las palabras con `python tools/release/joss_wordcount.py --check` (cuenta como el bot de JOSS:
`wc -w` del fichero entero, avisa sobre 1800 y alerta sobre 1999; el segundo número, sin cabecera ni
comentarios, **no** es el del bot) y los validadores de `tools/validation/` (ver abajo) en el mismo commit.

## Pendientes de v0.3.0 que vivían como comentarios en `paper/paper.md` (movidos 2026-10-27)

Los comentarios HTML y YAML se borraron del paper porque el bot de JOSS cuenta sus palabras; su contenido
se conserva aquí.

1. **Cifra 51 / 28** (párrafo «The repository carries a validation program of 51 scripts…»):
   `tools/release/validation_json_count.py` a `ed38323` (`origin/dev`, 2026-12-09; antes 49 / 27 a `6387d5a`, 2026-10-26). Cuenta los
   scripts de nivel superior cuyo código nombra un `.json` versionado bajo `tools/validation/`; no
   comprueba que haya un criterio de falsación ni un control negativo, así que el texto no lo afirma (decía
   «40 ... 26 ...», una cifra que nada reprodujo). `TODO(v0.3.0)`: recontar en el commit del release.
2. **Conteos de la divulgación de IA** (párrafo «As of commit `9e61814`…»): están fijados a `9e61814`, un commit
   de la rama de ese PR, no al release, que aún no existe. Desde 2026-12-09 el contador lee la clave del trailer sin distinguir mayúsculas
   (los squash de GitHub escriben `Co-authored-by:`), descarta coautores humanos y cuenta cada modelo una vez por commit;
   a `9e61814` da lo mismo que antes. `406937b` (PR #82, 2026-11-15) no trae trailer: si fue asistido, lo declara el
   autor en `ai_assisted_without_trailer.txt` (y el test que exige 13 entradas pasa a 14); si no, cambia el texto. Antes de etiquetar, regenerarlos en el padre del
   commit que los escribe (sección «AI-usage disclosure» de arriba) y sustituir los conteos del párrafo;
   `--check` debe pasar en ese sha.
3. **Autores** (cabecera YAML): L.P.-E. es el único implementador; su ORCID se verificó contra la API pública
   de ORCID el 2026-08-03. P.C. se añadió el 2026-09-22 por dirección del proyecto: JOSS
   (`submitting.html`) cuenta la «active project direction» como autoría, distinta de las contribuciones
   puramente financieras u organizativas que excluye. Su afiliación se confirmó contra `\institute` del
   manuscrito de A&A (`aa52082-24.tex`) y su ORCID contra el registro público.
4. **Figura del pipeline** (`paper/figures/make_pipeline.py`): las cajas nombran rutas de código a mano. Si
   se renombra `Clustering`, `IsochroneFitterKW`, `erotica.calibration` o `DataLoader`, hay que editar el
   script y regenerar `pipeline.png` y `pipeline.pdf` (`python paper/figures/make_pipeline.py`).


Instrucciones para completar el lanzamiento:

## ✅ Lo que ya está listo:

1. **Estructura del proyecto organizada**:
   - Paquete `erotica/` con submodulos organizados
   - Shims de compatibilidad en la raíz
   - Tests y documentación
   - **NUEVO**: Funcionalidad legacy migrada completamente

2. **Configuración del paquete**:
   - `pyproject.toml` configurado para v0.0.1
   - Metadatos completos y dependencias especificadas
   - Licencia AGPL-3.0 correctamente configurada
   - **NUEVO**: MANIFEST.in actualizado para excluir directorios obsoletos

3. **Documentación**:
   - `README.md` profesional con badges e instrucciones
   - `CHANGELOG.md` con historial de versiones
   - `CONTRIBUTING.md` con guías para colaboradores
   - **NUEVO**: `MIGRATION_NOTES.md` con detalles de migración

4. **Archivos de distribución**:
   - Source distribution: `erotica-<VERSION>.tar.gz` (incluye datos de test)
   - Wheel: `erotica-<VERSION>-py3-none-any.whl` (solo código)
   - **NUEVO**: Archivos legacy excluidos correctamente del paquete distribuido

## 🎯 Pasos finales para el release:

### 1. Commit y Push de cambios
```bash
# Verificar cambios
git status

# Añadir todos los archivos nuevos/modificados
git add .

# Commit con mensaje descriptivo
git commit -m "chore: prepare v0.0.1 release

- Update version to 0.0.1
- Add professional README with badges and installation instructions
- Create CHANGELOG.md for version tracking
- Add CONTRIBUTING.md with development guidelines
- Update project metadata and license configuration
- Create release script and MANIFEST.in
- Verify package build and distribution"

# Push al repositorio
git push origin main
```

### 2. Crear el tag de release
```bash
# Crear tag anotado
git tag -a v0.0.1 -m "Release v0.0.1: Initial alpha release of EROTICA

This is the first alpha release of EROTICA featuring:
- HDBSCAN-based clustering with Optuna optimization
- Comprehensive data loading and preprocessing
- Statistical analysis and visualization tools
- Modular package structure with organized submodules
- Backward-compatible shims for legacy imports"

# Push el tag
git push origin v0.0.1
```

### 3. Crear el GitHub Release
1. Ve a: https://github.com/notluquis/erotica/releases
2. Click "Create a new release"
3. Selecciona el tag "v0.0.1"
4. Título del release: "EROTICA v0.0.1 - Initial Alpha Release"
5. Descripción del release:

```markdown
# 🌟 EROTICA v0.0.1 - Initial Alpha Release

This is the first alpha release of **EROTICA** (Estimation, Recovery & Optimization, together with Inference, for Cluster Analysis), a Python package for analyzing star clusters using machine learning and Gaia data.

## ⚠️ Alpha Release Notice
This is an **alpha release** intended for development and testing. The API may change significantly in future versions. Not recommended for production scientific work yet.

## 🎯 Key Features
- **Advanced Clustering**: HDBSCAN with Optuna hyperparameter optimization
- **Gaia Integration**: Native support for Gaia, 2MASS, and WISE photometric systems
- **Data Processing**: Comprehensive preprocessing and quality control tools
- **Analysis Tools**: Statistical characterization and visualization capabilities
- **Modular Design**: Clean package structure with organized submodules

## 📦 Installation
```bash
# From source (recommended for v0.0.1)
git clone https://github.com/notluquis/erotica.git
cd EROTICA
pip install -e ".[dev]"
```

## 🚀 Quick Start
```python
import erotica

# Load and preprocess data
loader = erotica.DataLoader("catalog.ecsv")
data = loader.load_data(systems=["Gaia", "TMASS"])

preprocessor = erotica.DataPreprocessor(data)
good_data, bad_data = preprocessor.process()

# Perform clustering
clusterer = erotica.Clustering(good_data, bad_data)
clusterer.search(["pmra", "pmdec", "parallax"])

# Analyze results
analyzer = erotica.ClusterAnalyzer(clusterer.combined_data)
analyzer.run_analysis()
```

## 📋 What's New
- Initial public release with complete clustering workflow
- Organized package structure (`erotica.core`, `erotica.io`, `erotica.preprocess`, etc.)
- Backward-compatible shims for legacy import patterns
- Professional documentation and contribution guidelines
- Comprehensive test suite and development tools

## 🎯 Roadmap
- **v0.1.0**: Stable API and comprehensive documentation
- **v0.2.0**: PyPI distribution and additional algorithms
- **v1.0.0**: Production-ready release

## 👥 Author
- Lucas Pulgar-Escobar (Universidad de Concepción, Chile) — sole author, per `CITATION.cff` and
  `paper/paper.md`. This was a two-name "Contributors" list until 2026-08-04, which contradicted
  both; supporters of the companion science paper are acknowledged in the README instead.

## 📞 Support
- [GitHub Issues](https://github.com/notluquis/erotica/issues)
- [Discussions](https://github.com/notluquis/erotica/discussions)
- Email: lescobar2019@udec.cl
```

6. **Adjuntar archivos de distribución**:
   - Arrastra `dist/erotica-<VERSION>.tar.gz`
   - Arrastra `dist/erotica-<VERSION>-py3-none-any.whl`

7. Marca como "pre-release" (ya que es alpha)
8. Click "Publish release"

### 4. (Opcional) Preparar para PyPI

Si quieres publicar en PyPI más adelante:

```bash
# Instalar twine si no lo tienes
pip install twine

# Verificar los archivos
python -m twine check dist/*

# Subir a PyPI Test primero (recomendado)
python -m twine upload --repository testpypi dist/*

# Subir a PyPI real cuando esté listo
python -m twine upload dist/*
```

### 5. Verificar la instalación

Después del release, verifica que funciona:

```bash
# Clonar en un directorio nuevo
git clone https://github.com/notluquis/erotica.git erotica-test
cd erotica-test

# Instalar y probar
pip install -e .
python -c "import erotica; print('✅ EROTICA', erotica.__version__, 'instalado correctamente!')"
```

O, ya que el paquete está publicado, directamente desde PyPI:

```bash
pip install erotica
python -c "import erotica; print(erotica.__version__)"
```

## 🎉 ¡Felicidades!

¡Tu proyecto EROTICA v0.0.1 está listo para el mundo! Has creado:

- ✅ Un paquete Python profesional y bien organizado
- ✅ Documentación completa y guías de contribución
- ✅ Distribuciones listas para instalación
- ✅ Release en GitHub con archivos adjuntos
- ✅ Estructura escalable para futuras versiones

El proyecto está ahora en excelente estado para recibir contribuciones y comenzar a ser usado por la comunidad astronómica.

---

**Próximos pasos sugeridos:**
1. Añadir más tests y ejemplos de uso
2. Crear tutoriales en Jupyter notebooks
3. Escribir documentación técnica detallada
4. Planificar las características para v0.1.0
5. Promover el proyecto en comunidades relevantes

¡Excelente trabajo! 🌟
