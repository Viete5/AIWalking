"""ImGui client arrays for the compatibility context used by MuJoCo on macOS."""

import ctypes

from imgui_bundle import imgui as ui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
from OpenGL import GL as gl


class CompatibilityRenderer(GlfwRenderer):
    def _create_device_objects(self):
        # No shader program or VAO in the GL 2.1 path.
        self.index_type = gl.GL_UNSIGNED_SHORT if ui.INDEX_SIZE == 2 else gl.GL_UNSIGNED_INT

    def _invalidate_device_objects(self):
        self.index_type = None

    def render(self, data):
        self._update_textures()
        w, h = self.io.display_size
        sx, sy = self.io.display_framebuffer_scale
        data.scale_clip_rects(self.io.display_framebuffer_scale)
        gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
        gl.glPushClientAttrib(gl.GL_CLIENT_VERTEX_ARRAY_BIT)
        gl.glViewport(0, 0, int(w * sx), int(h * sy))
        for mode in (gl.GL_PROJECTION, gl.GL_MODELVIEW):
            gl.glMatrixMode(mode)
            gl.glPushMatrix()
            gl.glLoadIdentity()
            if mode == gl.GL_PROJECTION:
                gl.glOrtho(0, w, h, 0, -1, 1)
        for flag in (
            gl.GL_LIGHTING,
            gl.GL_FOG,
            gl.GL_CULL_FACE,
            gl.GL_DEPTH_TEST,
            gl.GL_ALPHA_TEST,
        ):
            gl.glDisable(flag)
        for flag in (gl.GL_BLEND, gl.GL_TEXTURE_2D, gl.GL_SCISSOR_TEST):
            gl.glEnable(flag)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        for flag in (gl.GL_VERTEX_ARRAY, gl.GL_TEXTURE_COORD_ARRAY, gl.GL_COLOR_ARRAY):
            gl.glEnableClientState(flag)
        ptr = ctypes.c_void_p
        for group in data.cmd_lists:
            base = group.vtx_buffer.data_address()
            gl.glVertexPointer(
                2, gl.GL_FLOAT, ui.VERTEX_SIZE, ptr(base + ui.VERTEX_BUFFER_POS_OFFSET)
            )
            gl.glTexCoordPointer(
                2, gl.GL_FLOAT, ui.VERTEX_SIZE, ptr(base + ui.VERTEX_BUFFER_UV_OFFSET)
            )
            gl.glColorPointer(
                4, gl.GL_UNSIGNED_BYTE, ui.VERTEX_SIZE, ptr(base + ui.VERTEX_BUFFER_COL_OFFSET)
            )
            for cmd in group.cmd_buffer:
                x, y, r, b = cmd.clip_rect
                gl.glScissor(int(x), int(h * sy - b), int(r - x), int(b - y))
                gl.glBindTexture(gl.GL_TEXTURE_2D, cmd.tex_ref.get_tex_id())
                gl.glDrawElements(
                    gl.GL_TRIANGLES,
                    cmd.elem_count,
                    self.index_type,
                    ptr(group.idx_buffer.data_address() + cmd.idx_offset * ui.INDEX_SIZE),
                )
        for mode in (gl.GL_MODELVIEW, gl.GL_PROJECTION):
            gl.glMatrixMode(mode)
            gl.glPopMatrix()
        gl.glPopClientAttrib()
        gl.glPopAttrib()
