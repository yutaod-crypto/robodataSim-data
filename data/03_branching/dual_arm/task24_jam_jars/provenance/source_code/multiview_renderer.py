"""Mixed-resolution MuJoCo cameras sharing one OpenGL resource context."""
import mujoco
import numpy as np
from mujoco import gl_context


class MultiViewRenderer:
    def __init__(self, model):
        self.model=model
        self.gl=gl_context.GLContext(960,720);self.gl.make_current()
        self.context=mujoco.MjrContext(model,mujoco.mjtFontScale.mjFONTSCALE_150.value)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN.value,self.context)
        self.scene=mujoco.MjvScene(model,maxgeom=10000)
        self.camera=mujoco.MjvCamera();self.camera.type=mujoco.mjtCamera.mjCAMERA_FIXED
        self.option=mujoco.MjvOption();self.option.geomgroup[0]=0;self.option.sitegroup[:]=0

    def render(self,data,camera,width=480,height=360):
        self.gl.make_current();self.camera.fixedcamid=self.model.camera(camera).id
        mujoco.mjv_updateScene(self.model,data,self.option,None,self.camera,mujoco.mjtCatBit.mjCAT_ALL.value,self.scene)
        rect=mujoco.MjrRect(0,0,width,height)
        mujoco.mjr_render(rect,self.scene,self.context)
        pixels=np.empty((height,width,3),dtype=np.uint8)
        mujoco.mjr_readPixels(pixels,None,rect,self.context)
        return pixels[::-1].copy()

    def close(self):
        self.gl.make_current();self.context.free();self.gl.free()
