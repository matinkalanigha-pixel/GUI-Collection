# 🔴 CRIMSON ASCII EYES

### Interactive Procedural ASCII Horror Eyes

CRIMSON ASCII EYES is an experimental Python graphics project that creates an interactive horror-style eye experience using **NumPy and Pygame**.

The project combines mathematical spherical rendering, procedural eye textures, mouse tracking, red vascular details, dynamic lighting, and animated horror elements to create a dark ASCII-based visual experience.

It includes two independent versions: a dual-eye experience and a single-eye experience.

---

## 🎬 Project Showcase

<p align="center">
  <img src="assets/showcase.gif" width="850" alt="CRIMSON ASCII EYES Showcase">
</p>

*The showcase contains rendered project previews. It is not a live screen recording.*

### Concept Art

<p align="center">
  <img src="assets/concept-art.png" width="850" alt="CRIMSON Horror Concept Art">
</p>

*This is an artistic concept image illustrating the project's horror direction, not an actual application screenshot.*

### Original photo
<p align="center">
  <img src="assets/ascii-output-reference.png" width="850" alt="Original photo">
</p>

![single-eye](assets/single-eye.png)

*These are the real photos of the project.*

---

## ✨ Features

### 👁️ Procedural Eye Rendering

- Spherical eye geometry using mathematical surface mapping.
- Dynamic 3D-style eye rotation.
- Mouse-controlled eye movement.
- Detailed iris structures and radial fibers.
- Deep black pupils.
- Procedural red blood vessels on the sclera.
- Corneal reflections and wet-surface highlights.
- Dynamic directional lighting.
- Ambient occlusion and spherical shading.
- Automatic blinking.
- Subtle involuntary eye movements.

### 👀 Dual-Eye Experience

The dual-eye version renders two independently positioned eyes.

Features include:

- Independent eye orientation.
- Binocular mouse tracking.
- Natural convergence toward the cursor.
- Synchronized blinking.
- Separate spherical surface calculations.
- Matching human and reptile appearances.

Each eye calculates its own viewing direction toward the mouse pointer.

### 🐊 Human / Crocodile Transformation

The project features two visual eye modes.

**Human Mode**

- Round pupils.
- Red iris coloration.
- Detailed white sclera.
- Branched red blood vessels.
- Detailed eyelids.
- Corneal reflections.

**Crocodile / Reptile Mode**

- Vertical slit pupils.
- Amber and copper iris coloration.
- Reptilian eyelid geometry.
- Raised brow structures.
- Overlapping skin-like scales.
- Different shading and surface details.

**How to switch:**

Right-click anywhere inside the application to switch between Human Mode and Crocodile Mode.

In the dual-eye version, both eyes change modes together.

### 😈 Animated Horror Grin

The dual-eye version includes a procedural animated horror grin.

Features include:

- Wide crescent-shaped smile.
- Sharp triangular teeth.
- Irregular tooth shapes and spacing.
- Dark mouth interior.
- Animated jaw movement.
- Sinister visual expression.

The grin is displayed by default.

Press `G` to show or hide it.

This is a visual animation. No laugh audio is generated.

### 🩸 Sclera Blood Vessels

The white part of the eye contains procedural red blood vessels.

- Curved vessel structures.
- Main vessels and smaller branches.
- Different vessel thicknesses.
- Surface-based spherical mapping.
- Vessels follow eye rotation.
- Vessel paths remain attached to the visible eyeball surface.

### 🎨 ASCII Rendering Engine

The final visual output is converted into colored ASCII characters.

The rendering pipeline includes:

- Procedural RGB image generation.
- Character-based brightness mapping.
- Custom red and white color palettes.
- Cell-based image sampling.
- Glyph atlas generation.
- Fast ASCII surface composition.

The visual appearance is generated mathematically rather than using static eye images.

---


## 🖱️ Controls

### Dual-Eye Mode

- Move the mouse to control both eye directions.
- Right-click to switch between Human Mode and Crocodile Mode.
- Press `G` to show or hide the animated horror grin.
- Press `ESC` to exit.

### Single-Eye Mode

- Move the mouse to control the eye direction.
- Right-click to switch between Human Mode and Crocodile Mode.
- Press `ESC` to exit.

---

## 📂 Project Structure

```text
CRIMSON-ASCII-EYES/
│
├── assets/
│   ├── single-eye-mode.png
│   ├── reptile-look-right.png
│   └── ascii-output-reference.png
│
├── twoeye-finished.py
├── eye-finish.py
├── README.md
├── requirements.txt
├── CONTRIBUTING.md
├── CHANGELOG.md
└── .gitignore
```

### Available Versions

| File | Description |
|---|---|
| `twoeye-finished.py` | Two-eye version with binocular tracking, reptile transformation and animated horror grin |
| `eye-finish.py` | Single-eye version with spherical rendering, mouse tracking and human/reptile transformation |

The dual-eye version is the main recommended experience.

---

## ⚙️ Requirements

The project requires:

- Python 3.9 or newer
- NumPy
- Pygame
- Git (optional, for cloning the repository)

No external eye models or image assets are required to run the rendering engine.

## Installation

## 1. Clone the repository

```bash
git clone https://github.com/matinkalanigha-pixel/CRIMSON-ASCII-EYES.git
cd CRIMSON-ASCII-EYES
```

## 2. Create a virtual environment

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. ▶️ Run the project

### Single-Eye Version

```bash
python eye-finish.py
```

### Dual-Eye Version

```bash
python twoeye-finished.py
```

## Requirements

The current project requires:

```text
numpy
pygame
```
---

## 🛠️ Customization

The rendering engine can be modified and experimented with.

Some configurable areas include:

- Rendering resolution.
- ASCII character density.
- Eye dimensions and proportions.
- Iris and pupil geometry.
- Lighting direction and intensity.
- Blood vessel distribution.
- Eye tracking sensitivity.
- Blink timing.
- Reptilian eye appearance.
- Corneal reflections.
- Horror visual effects.

Users are encouraged to experiment with the rendering system and develop their own visual variations.

---

## 🤝 Contributions, Forks & Modifications

Contributions and experimental modifications are welcome.

You are encouraged to:

- Improve the rendering engine.
- Experiment with eye geometry.
- Develop new eye appearances.
- Improve the ASCII conversion pipeline.
- Add visual effects.
- Optimize performance.
- Introduce new animation techniques.

### Original Source Attribution

If you fork, modify, or redistribute this project, please preserve its original attribution.

Modified versions should clearly identify:

1. The original project name.
2. The original repository URL.
3. The original version or release used.
4. The person responsible for modifications.
5. A description of the changes.

Please do not present the original implementation as entirely your own work.

### Suggested Attribution Format

Include the following in your README or source-code header when publishing a modified version:

```text
Based on:
CRIMSON ASCII EYES

Original Repository:
https://github.com/matinkalanigha-pixel/CRIMSON-ASCII-EYES

Original Version:
v1.0.0

Modified By:
YOUR_NAME

Modifications:
Describe your changes here.
```

### Contributions

If you create an improvement that could benefit the original project, consider submitting a Pull Request.

Please describe your modifications clearly so they can be reviewed.

---

## 📌 Technical Notes

CRIMSON ASCII EYES is a procedural graphics experiment.

Its 3D appearance is produced through mathematical spherical surface mapping, rotation, lighting, shading and corneal reflection calculations.

It does not use a conventional 3D modeling engine.

The final display is an ASCII representation of the rendered image. Therefore, the available character resolution affects the amount of visible detail.

Performance may vary depending on hardware, display resolution and rendering configuration.

---
## 👨‍💻 Creator

**Created and developed by:** matinkalanigha-pixel

**GitHub:** https://github.com/matinkalanigha-pixel

**Project:** CRIMSON ASCII EYES

Thank you to everyone who contributes ideas, improvements, bug reports, and feedback.

---
## 📜 License

No software license has been selected for this repository yet.

A public GitHub repository is publicly viewable, but public visibility alone does not grant permission to reuse, modify, or redistribute its code.

Please contact the project author for permission before reusing or redistributing this project.

---

## 👁️ Project Information

**Project:** CRIMSON ASCII EYES

**Language:** Python

**Graphics Libraries:** NumPy, Pygame

**Rendering Style:** Procedural ASCII Graphics

**Visual Style:** Dark / Crimson / Horror

**Interaction:** Real-Time Mouse Tracking

**Main Versions:** Dual-Eye and Single-Eye

---

### Explore. Experiment. Create. Preserve Attribution.

If you build something interesting using this project, remember to acknowledge the original source.
