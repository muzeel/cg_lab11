import sys
import math
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QColorDialog, QLabel, QGroupBox, QOpenGLWidget
)
from PyQt5.QtGui import QSurfaceFormat, QColor
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

# ШЕЙДЕРЫ (GLSL 330 core)

VERT_POS_ONLY = """
#version 330 core
layout(location = 0) in vec3 aPos;
void main() {
    gl_Position = vec4(aPos, 1.0);
}
"""

# Константный цвет
FRAG_CONST_COLOR = """
#version 330 core
out vec4 FragColor;
void main() {
    FragColor = vec4(0.95, 0.55, 0.20, 1.0);   // <-- КОНСТАНТА
}
"""

# Цвет приходит через uniform-переменную
FRAG_UNIFORM_COLOR = """
#version 330 core
out vec4 FragColor;
uniform vec3 uColor;                            // <-- UNIFORM
void main() {
    FragColor = vec4(uColor, 1.0);
}
"""

# Градиент
VERT_GRADIENT = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
out vec3 vColor;
void main() {
    gl_Position = vec4(aPos, 1.0);
    vColor = aColor;                            // <-- АТРИБУТ
}
"""

FRAG_GRADIENT = """
#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
"""

# Геометрия

def make_quad():
    """Четырёхугольник: 2 треугольника = 6 вершин (18 float)."""
    return np.array([
        -0.7, -0.7, 0.0,   # треугольник 1
         0.7, -0.7, 0.0,
         0.7,  0.7, 0.0,
        -0.7, -0.7, 0.0,   # треугольник 2
         0.7,  0.7, 0.0,
        -0.7,  0.7, 0.0,
    ], dtype=np.float32)


def make_fan(segments=12, radius=1.55, apex=(0.0, -0.85),
             angle_start=55.0, angle_end=125.0):
    """Веер: треугольники с общей вершиной-основанием (apex),
    расходящиеся дугой вверх."""
    ax, ay = apex
    a_start = math.radians(angle_start)
    a_end   = math.radians(angle_end)
    verts = []
    for i in range(segments):
        t1 = a_start + (a_end - a_start) * i / segments
        t2 = a_start + (a_end - a_start) * (i + 1) / segments
        # общая вершина-основание (apex) — дублируется в каждом треугольнике
        verts.extend([ax, ay, 0.0])
        # две точки на дуге
        verts.extend([ax + radius * math.cos(t1),
                      ay + radius * math.sin(t1), 0.0])
        verts.extend([ax + radius * math.cos(t2),
                      ay + radius * math.sin(t2), 0.0])
    return np.array(verts, dtype=np.float32)


def make_pentagon(radius=0.85):
    """Правильный пятиугольник: 5 треугольников от центра к сторонам."""
    n = 5
    verts = []
    for i in range(n):
        a1 = 2.0 * math.pi * i / n + math.pi / 2.0
        a2 = 2.0 * math.pi * (i + 1) / n + math.pi / 2.0
        verts.extend([0.0, 0.0, 0.0])
        verts.extend([radius * math.cos(a1), radius * math.sin(a1), 0.0])
        verts.extend([radius * math.cos(a2), radius * math.sin(a2), 0.0])
    return np.array(verts, dtype=np.float32)


def make_colors(positions):
    """Цвет каждой вершины (RGB) — по координатам x, y:
       x → красный канал, y → зелёный канал, b — фиксированный."""
    colors = []
    for i in range(0, len(positions), 3):
        x = positions[i]
        y = positions[i + 1]
        r = (x + 1.0) * 0.5      # [-1, 1] → [0, 1]
        g = (y + 1.0) * 0.5
        b = 0.65
        colors.extend([r, g, b])
    return np.array(colors, dtype=np.float32)

# Виджет OpenGL
class GLWidget(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_shape   = 'quad'
        self.current_shading = 'const'
        self.uniform_color   = (0.10, 0.70, 0.90)
        self.programs = {}
        self.shapes   = {}      # name -> (vao, vertex_count)

    # ------------------------------------------------------------------
    def initializeGL(self):
        # --- Компилируем три программы ---
        self.programs['const'] = compileProgram(
            compileShader(VERT_POS_ONLY,     GL_VERTEX_SHADER),
            compileShader(FRAG_CONST_COLOR,  GL_FRAGMENT_SHADER),
        )
        self.programs['uniform'] = compileProgram(
            compileShader(VERT_POS_ONLY,     GL_VERTEX_SHADER),
            compileShader(FRAG_UNIFORM_COLOR,GL_FRAGMENT_SHADER),
        )
        self.programs['gradient'] = compileProgram(
            compileShader(VERT_GRADIENT,     GL_VERTEX_SHADER),
            compileShader(FRAG_GRADIENT,     GL_FRAGMENT_SHADER),
        )

        # --- Создаём VAO+VBO для каждой фигуры ---
        geometry = {
            'quad':     make_quad(),
            'fan':      make_fan(segments=12),
            'pentagon': make_pentagon(),
        }
        for name, positions in geometry.items():
            colors = make_colors(positions)
            self.shapes[name] = self._make_vao(positions, colors)

        glClearColor(0.13, 0.13, 0.16, 1.0)

    # ------------------------------------------------------------------
    def _make_vao(self, positions, colors):
        """Собираем VAO: attribute 0 = позиция, attribute 1 = цвет."""
        vao = glGenVertexArrays(1)
        glBindVertexArray(vao)

        # VBO с позициями (attribute 0)
        vbo_pos = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos)
        data_pos = positions.tobytes()
        glBufferData(GL_ARRAY_BUFFER, len(data_pos), data_pos, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
        glEnableVertexAttribArray(0)

        # VBO с цветами (attribute 1)
        vbo_col = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo_col)
        data_col = colors.tobytes()
        glBufferData(GL_ARRAY_BUFFER, len(data_col), data_col, GL_STATIC_DRAW)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)
        return vao, len(positions) // 3   # количество вершин

    # ------------------------------------------------------------------
    def resizeGL(self, w, h):
        glViewport(0, 0, max(1, w), max(1, h))

    # ------------------------------------------------------------------
    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT)

        # Выбираем программу по текущему способу закрашивания
        program = self.programs[self.current_shading]
        glUseProgram(program)

        # Для uniform-режима передаём цвет из Python
        if self.current_shading == 'uniform':
            loc = glGetUniformLocation(program, "uColor")
            glUniform3f(loc, *self.uniform_color)

        # Рисуем фигуру
        vao, count = self.shapes[self.current_shape]
        glBindVertexArray(vao)
        glDrawArrays(GL_TRIANGLES, 0, count)
        glBindVertexArray(0)

    # ------------------------------------------------------------------
    # Слоты управления
    def set_shape(self, shape):
        self.current_shape = shape
        self.update()

    def set_shading(self, shading):
        self.current_shading = shading
        self.update()

    def set_uniform_color(self, rgb):
        self.uniform_color = rgb
        self.update()

# UI
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.gl = GLWidget()

        central = QWidget()
        layout  = QVBoxLayout()
        layout.addWidget(self.gl, stretch=1)

        # --- Выбор фигуры ---
        shape_box    = QGroupBox("Фигура (glDrawArrays(GL_TRIANGLES, 0, N))")
        shape_layout = QHBoxLayout()
        for name, label in [
            ('quad',     'Четырёхугольник\n(2 треугольника, 6 вершин)'),
            ('fan',      'Веер\n(12 треугольников, 36 вершин)'),
            ('pentagon', 'Пятиугольник\n(5 треугольников, 15 вершин)'),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked, n=name: self.gl.set_shape(n))
            shape_layout.addWidget(btn)
        shape_box.setLayout(shape_layout)
        layout.addWidget(shape_box)

        # --- Выбор закрашивания ---
        shading_box    = QGroupBox("Закрашивание")
        shading_layout = QHBoxLayout()
        for name, label in [
            ('const',    'Плоское — константа в шейдере'),
            ('uniform',  'Плоское — uniform из Python'),
            ('gradient', 'Градиент — по цвету вершин'),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda checked, n=name: self.gl.set_shading(n))
            shading_layout.addWidget(btn)
        shading_box.setLayout(shading_layout)
        layout.addWidget(shading_box)

        # --- Выбор uniform-цвета ---
        color_box    = QGroupBox("Цвет uniform-переменной (для режима uniform)")
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton("Выбрать цвет…")
        self.color_btn.clicked.connect(self._pick_color)
        self.color_swatch = QLabel()
        self.color_swatch.setFixedSize(60, 25)
        self._update_swatch()
        color_layout.addWidget(self.color_btn)
        color_layout.addWidget(self.color_swatch)
        color_layout.addStretch()
        color_box.setLayout(color_layout)
        layout.addWidget(color_box)

        central.setLayout(layout)
        self.setCentralWidget(central)
        self.setWindowTitle("ЛР №11 — 2D-фигуры, плоское и градиентное закрашивание")
        self.resize(950, 780)

    def _pick_color(self):
        r, g, b = self.gl.uniform_color
        initial = QColor(int(r*255), int(g*255), int(b*255))
        c = QColorDialog.getColor(initial, self, "Цвет uniform")
        if c.isValid():
            self.gl.set_uniform_color((c.redF(), c.greenF(), c.blueF()))
            self._update_swatch()

    def _update_swatch(self):
        r, g, b = self.gl.uniform_color
        self.color_swatch.setStyleSheet(
            f"background-color: rgb({int(r*255)},{int(g*255)},{int(b*255)});"
            f"border: 1px solid black;"
        )


# =====================================================================
def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()