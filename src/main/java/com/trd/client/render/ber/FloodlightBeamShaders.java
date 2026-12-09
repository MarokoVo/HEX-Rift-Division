package com.trd.client.render.ber;

import com.hex.hexrender.direct.HexIrisBridge;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.GlStateManager;
import com.mojang.blaze3d.shaders.Uniform;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.VertexFormat;
import com.trd.main.MainRegistry;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.ShaderInstance;
import net.minecraft.resources.ResourceLocation;
import net.neoforged.neoforge.client.event.RegisterShadersEvent;
import org.joml.Matrix4f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL12;
import org.lwjgl.opengl.GL14;
import org.lwjgl.opengl.GL30;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * Dual-path volumetric beam shader & RenderType registry for Floodlight 2.0,
 * following the exact {@code RegisterShadersEvent} + {@link HexIrisBridge#hasActiveShaders()} pattern
 * from {@code HexRenderTypes} in {@code hexrender-2.0.0.jar}.
 *
 * <ul>
 *   <li><b>Path A (Vanilla — shaders OFF):</b> Custom per-pixel GLSL core shader {@code trd:floodlight_beam}
 *       ({@link DefaultVertexFormat#NEW_ENTITY}, {@code ADDITIVE_TRANSPARENCY} GL_ONE/GL_ONE, ZERO vanilla fog,
 *       per-pixel {@code sinTheta}-compensated Fresnel, analytical Gaussian discs, and IGN dithering) rendered
 *       directly during the BlockEntity pass.</li>
 *   <li><b>Path B (Iris / Shaderpacks — shaders ON):</b> Deferred to {@code RenderLevelStageEvent.Stage.AFTER_LEVEL}
 *       after Iris {@code finalizeLevelRendering()} sets {@code isRenderingWorld = false} (preserving scene depth
 *       in {@code mainRenderTarget} while bypassing shaderpack {@code gbuffers_spidereyes} blend-off / {@code a < 0.1}
 *       discard). Runs {@code trd:floodlight_beam} directly onto the final frame (or falls back to pure-additive
 *       {@code RENDERTYPE_EYES_SHADER} + {@code LIGHTNING_TRANSPARENCY} if {@code BEAM_SHADER == null}).</li>
 * </ul>
 */
public final class FloodlightBeamShaders {

    private static final Logger LOGGER = LoggerFactory.getLogger("TRD-FloodlightBeamShaders");
    private static final long SHADER_CHECK_INTERVAL_NANOS = 250_000_000L;

    public static final ResourceLocation CONE_FALLBACK_TEXTURE =
            ResourceLocation.fromNamespaceAndPath(MainRegistry.MOD_ID, "textures/misc/floodlight_beam_cone.png");
    public static final ResourceLocation DISC_FALLBACK_TEXTURE =
            ResourceLocation.fromNamespaceAndPath(MainRegistry.MOD_ID, "textures/misc/floodlight_beam_disc.png");

    public static ShaderInstance BEAM_SHADER;

    // Cached optional shader uniforms (populated once on shader reload -> zero per-frame allocations)
    private static Uniform UNIFORM_INV_PROJ_MAT;
    private static Uniform UNIFORM_SHADER_MODE;
    private static Uniform UNIFORM_BEAM_TIME;
    private static Uniform UNIFORM_ATMOSPHERE_FACTOR;
    private static Uniform UNIFORM_DEPTH_SOFT_ENABLED;
    private static Uniform UNIFORM_DEPTH_SCREEN_SIZE;
    private static Uniform UNIFORM_CAMERA_WORLD_POS;
    private static Uniform UNIFORM_BEAM_APEX;
    private static Uniform UNIFORM_BEAM_AXIS;
    private static Uniform UNIFORM_BEAM_PARAMS;
    private static Uniform UNIFORM_BEAM_COLOR;
    private static Uniform UNIFORM_BEAM_META;

    // Lightweight private FBO/texture for spec-compliant once-per-frame scene depth copy (primitive ints -> 0 allocs)
    private static int depthCopyFbo = 0;
    private static int depthCopyTex = 0;
    private static int depthCopyWidth = 0;
    private static int depthCopyHeight = 0;
    private static int depthCopyFormat = 0;

    private static final RenderType VANILLA_CONE_TYPE = BeamRenderTypes.createVanillaCone();
    private static final RenderType VANILLA_DISC_TYPE = BeamRenderTypes.createVanillaDisc();
    private static final RenderType VANILLA_ARC_TYPE = BeamRenderTypes.createVanillaArc();
    private static final RenderType SHADER_POST_VOLUME_TYPE = BeamRenderTypes.createShaderPostVolume(true);
    private static final RenderType SHADER_POST_VOLUME_LEQUAL_TYPE = BeamRenderTypes.createShaderPostVolume(false);
    private static final RenderType SHADER_POST_CONE_TYPE = BeamRenderTypes.createShaderPostCone();
    private static final RenderType SHADER_POST_DISC_TYPE = BeamRenderTypes.createShaderPostDisc();
    private static final RenderType SHADER_POST_ARC_TYPE = BeamRenderTypes.createShaderPostArc();
    private static final RenderType SHADER_CONE_TYPE = BeamRenderTypes.createShaderCone(CONE_FALLBACK_TEXTURE);
    private static final RenderType SHADER_DISC_TYPE = BeamRenderTypes.createShaderDisc(DISC_FALLBACK_TEXTURE);

    // Cached 250ms Iris shaderpack status -> zero per-frame reflection overhead
    private static boolean shaderCheckInitialized = false;
    private static boolean cachedHasActiveShaders = false;
    private static long lastShaderCheckNanos = 0L;

    private FloodlightBeamShaders() {
    }

    public static void onRegisterShaders(RegisterShadersEvent event) {
        try {
            event.registerShader(
                    new ShaderInstance(
                            event.getResourceProvider(),
                            ResourceLocation.fromNamespaceAndPath(MainRegistry.MOD_ID, "floodlight_beam"),
                            DefaultVertexFormat.NEW_ENTITY
                    ),
                    shader -> {
                        BEAM_SHADER = shader;
                        UNIFORM_INV_PROJ_MAT = shader.getUniform("InvProjMat");
                        UNIFORM_SHADER_MODE = shader.getUniform("ShaderMode");
                        UNIFORM_BEAM_TIME = shader.getUniform("BeamTime");
                        UNIFORM_ATMOSPHERE_FACTOR = shader.getUniform("AtmosphereFactor");
                        UNIFORM_DEPTH_SOFT_ENABLED = shader.getUniform("DepthSoftEnabled");
                        UNIFORM_DEPTH_SCREEN_SIZE = shader.getUniform("DepthScreenSize");
                        UNIFORM_CAMERA_WORLD_POS = shader.getUniform("CameraWorldPos");
                        UNIFORM_BEAM_APEX = shader.getUniform("BeamApex");
                        UNIFORM_BEAM_AXIS = shader.getUniform("BeamAxis");
                        UNIFORM_BEAM_PARAMS = shader.getUniform("BeamParams");
                        UNIFORM_BEAM_COLOR = shader.getUniform("BeamColor");
                        UNIFORM_BEAM_META = shader.getUniform("BeamMeta");
                        resetPostLevelUniforms();
                    }
            );
        } catch (IOException e) {
            LOGGER.error("Failed to load TRD floodlight volumetric beam shader (trd:floodlight_beam)", e);
        }
    }

    /**
     * Returns {@code true} when an Iris/Oculus shaderpack is active (cached every 250ms -> 0 allocs/frame).
     */
    public static boolean hasActiveShaderPack() {
        long now = System.nanoTime();
        if (!shaderCheckInitialized || (now - lastShaderCheckNanos) >= SHADER_CHECK_INTERVAL_NANOS) {
            shaderCheckInitialized = true;
            lastShaderCheckNanos = now;
            cachedHasActiveShaders = HexIrisBridge.hasActiveShaders();
        }
        return cachedHasActiveShaders;
    }

    /**
     * Returns {@code true} when Path A (vanilla custom per-pixel GLSL {@code trd:floodlight_beam}) should run.
     */
    public static boolean useVanillaCustomShader() {
        return !hasActiveShaderPack() && BEAM_SHADER != null;
    }

    public static RenderType coneType(boolean useCustomShader) {
        return useCustomShader ? VANILLA_CONE_TYPE : SHADER_CONE_TYPE;
    }

    public static RenderType discType(boolean useCustomShader) {
        return useCustomShader ? VANILLA_DISC_TYPE : SHADER_DISC_TYPE;
    }

    public static RenderType arcType(boolean useCustomShader) {
        return useCustomShader ? VANILLA_ARC_TYPE : SHADER_DISC_TYPE;
    }

    /**
     * Post-tonemap Screen-blended RenderTypes for the deferred {@code AFTER_LEVEL} shaderpack pass.
     * Leaves vanilla {@code VANILLA_CONE_TYPE} / {@code VANILLA_DISC_TYPE} / {@code VANILLA_ARC_TYPE} untouched.
     */
    public static RenderType postConeType(boolean useCustomShader) {
        return useCustomShader ? SHADER_POST_CONE_TYPE : SHADER_CONE_TYPE;
    }

    public static RenderType postDiscType(boolean useCustomShader) {
        return useCustomShader ? SHADER_POST_DISC_TYPE : SHADER_DISC_TYPE;
    }

    public static RenderType postArcType(boolean useCustomShader) {
        return useCustomShader ? SHADER_POST_ARC_TYPE : SHADER_DISC_TYPE;
    }

    /**
     * Single-pass analytical volumetric bounding-frustum RenderType for {@code AFTER_LEVEL}:
     * draws inward-facing back faces with hardware {@code CULL} + Screen blending. When scene depth copy is
     * active, uses {@code NO_DEPTH_TEST} so terrain/mobs entering the cone never carve cutout holes (exact
     * analytical occlusion happens per-pixel against {@code Sampler0}).
     */
    public static RenderType postVolumeType(boolean depthSoftEnabled) {
        return depthSoftEnabled ? SHADER_POST_VOLUME_TYPE : SHADER_POST_VOLUME_LEQUAL_TYPE;
    }

    /**
     * Configures cached per-frame {@code trd:floodlight_beam} shaderpack uniforms (zero per-frame allocations).
     */
    public static void setPostLevelFrameUniforms(float shaderMode, float beamTime, float atmosphereFactor,
                                                 boolean depthSoftEnabled, int screenWidth, int screenHeight,
                                                 Matrix4f invProjMat, float camModX, float camModY, float camModZ) {
        if (UNIFORM_SHADER_MODE != null) {
            UNIFORM_SHADER_MODE.set(shaderMode);
        }
        if (UNIFORM_BEAM_TIME != null) {
            UNIFORM_BEAM_TIME.set(beamTime);
        }
        if (UNIFORM_ATMOSPHERE_FACTOR != null) {
            UNIFORM_ATMOSPHERE_FACTOR.set(atmosphereFactor);
        }
        if (UNIFORM_DEPTH_SOFT_ENABLED != null) {
            UNIFORM_DEPTH_SOFT_ENABLED.set(depthSoftEnabled ? 1.0f : 0.0f);
        }
        if (UNIFORM_DEPTH_SCREEN_SIZE != null) {
            UNIFORM_DEPTH_SCREEN_SIZE.set((float) Math.max(1, screenWidth), (float) Math.max(1, screenHeight));
        }
        if (UNIFORM_INV_PROJ_MAT != null && invProjMat != null) {
            UNIFORM_INV_PROJ_MAT.set(invProjMat);
        }
        if (UNIFORM_CAMERA_WORLD_POS != null) {
            UNIFORM_CAMERA_WORLD_POS.set(camModX, camModY, camModZ);
        }
    }

    /**
     * Configures cached per-segment analytical cone uniforms (zero per-frame allocations).
     */
    public static void setAnalyticalSegmentUniforms(float apexX, float apexY, float apexZ,
                                                    float axisX, float axisY, float axisZ,
                                                    float cosHalfAngle, float startDist, float endDist, float hitSurfaceFlag,
                                                    float colR, float colG, float colB,
                                                    float startMode, float endMode, float intensity, float isNeutralFlag) {
        if (UNIFORM_BEAM_APEX != null) {
            UNIFORM_BEAM_APEX.set(apexX, apexY, apexZ);
        }
        if (UNIFORM_BEAM_AXIS != null) {
            UNIFORM_BEAM_AXIS.set(axisX, axisY, axisZ);
        }
        if (UNIFORM_BEAM_PARAMS != null) {
            UNIFORM_BEAM_PARAMS.set(cosHalfAngle, startDist, endDist, hitSurfaceFlag);
        }
        if (UNIFORM_BEAM_COLOR != null) {
            UNIFORM_BEAM_COLOR.set(colR, colG, colB);
        }
        if (UNIFORM_BEAM_META != null) {
            UNIFORM_BEAM_META.set(startMode, endMode, intensity, isNeutralFlag);
        }
    }

    /**
     * Resets optional shaderpack uniforms back to their vanilla defaults ({@code ShaderMode = 0.0}).
     */
    public static void resetPostLevelUniforms() {
        setPostLevelFrameUniforms(0.0f, 0.0f, 1.0f, false, 1, 1, null, 0.0f, 0.0f, 0.0f);
    }

    public static int getDepthCopyTexId() {
        return depthCopyTex;
    }

    /**
     * Copies {@code mainTarget}'s depth buffer once per frame into a private format-matched depth texture
     * for soft scene-depth feathering without creating an OpenGL FBO read/write feedback loop.
     * Reallocates ONLY on viewport resize or depth format change (zero steady-state allocations).
     */
    public static boolean copyMainDepthBuffer(RenderTarget mainTarget) {
        if (mainTarget == null || mainTarget.width <= 0 || mainTarget.height <= 0) {
            return false;
        }
        int srcDepthTex = mainTarget.getDepthTextureId();
        if (srcDepthTex <= 0) {
            return false;
        }

        int width = mainTarget.width;
        int height = mainTarget.height;
        int prevReadFbo = GL11.glGetInteger(GL30.GL_READ_FRAMEBUFFER_BINDING);
        int prevDrawFbo = GL11.glGetInteger(GL30.GL_DRAW_FRAMEBUFFER_BINDING);
        int prevTex = GL11.glGetInteger(GL11.GL_TEXTURE_BINDING_2D);
        try {
            GL11.glBindTexture(GL11.GL_TEXTURE_2D, srcDepthTex);
            int srcFormat = GL11.glGetTexLevelParameteri(GL11.GL_TEXTURE_2D, 0, GL11.GL_TEXTURE_INTERNAL_FORMAT);
            if (srcFormat <= 0) {
                srcFormat = GL14.GL_DEPTH_COMPONENT24;
            }

            if (depthCopyFbo == 0 || depthCopyTex == 0
                    || depthCopyWidth != width || depthCopyHeight != height || depthCopyFormat != srcFormat) {
                if (depthCopyFbo == 0) {
                    depthCopyFbo = GL30.glGenFramebuffers();
                }
                if (depthCopyTex == 0) {
                    depthCopyTex = GL11.glGenTextures();
                }

                int pixelFormat;
                int pixelType;
                int attachment;
                if (srcFormat == GL30.GL_DEPTH24_STENCIL8) {
                    pixelFormat = GL30.GL_DEPTH_STENCIL;
                    pixelType = GL30.GL_UNSIGNED_INT_24_8;
                    attachment = GL30.GL_DEPTH_STENCIL_ATTACHMENT;
                } else if (srcFormat == GL30.GL_DEPTH32F_STENCIL8) {
                    pixelFormat = GL30.GL_DEPTH_STENCIL;
                    pixelType = GL30.GL_FLOAT_32_UNSIGNED_INT_24_8_REV;
                    attachment = GL30.GL_DEPTH_STENCIL_ATTACHMENT;
                } else if (srcFormat == GL30.GL_DEPTH_COMPONENT32F) {
                    pixelFormat = GL11.GL_DEPTH_COMPONENT;
                    pixelType = GL11.GL_FLOAT;
                    attachment = GL30.GL_DEPTH_ATTACHMENT;
                } else {
                    pixelFormat = GL11.GL_DEPTH_COMPONENT;
                    pixelType = GL11.GL_UNSIGNED_INT;
                    attachment = GL30.GL_DEPTH_ATTACHMENT;
                }

                GL11.glBindTexture(GL11.GL_TEXTURE_2D, depthCopyTex);
                GL11.glTexImage2D(GL11.GL_TEXTURE_2D, 0, srcFormat, width, height, 0, pixelFormat, pixelType, (ByteBuffer) null);
                GL11.glTexParameteri(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MIN_FILTER, GL11.GL_NEAREST);
                GL11.glTexParameteri(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_MAG_FILTER, GL11.GL_NEAREST);
                GL11.glTexParameteri(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_WRAP_S, GL12.GL_CLAMP_TO_EDGE);
                GL11.glTexParameteri(GL11.GL_TEXTURE_2D, GL11.GL_TEXTURE_WRAP_T, GL12.GL_CLAMP_TO_EDGE);
                GL11.glTexParameteri(GL11.GL_TEXTURE_2D, GL14.GL_TEXTURE_COMPARE_MODE, GL11.GL_NONE);

                GL30.glBindFramebuffer(GL30.GL_FRAMEBUFFER, depthCopyFbo);
                // Clear stale attachment before attaching in case depth/stencil format switched
                GL30.glFramebufferTexture2D(GL30.GL_FRAMEBUFFER, GL30.GL_DEPTH_STENCIL_ATTACHMENT, GL11.GL_TEXTURE_2D, 0, 0);
                GL30.glFramebufferTexture2D(GL30.GL_FRAMEBUFFER, attachment, GL11.GL_TEXTURE_2D, depthCopyTex, 0);
                GL11.glDrawBuffer(GL11.GL_NONE);
                GL11.glReadBuffer(GL11.GL_NONE);

                int status = GL30.glCheckFramebufferStatus(GL30.GL_FRAMEBUFFER);
                if (status != GL30.GL_FRAMEBUFFER_COMPLETE) {
                    destroyDepthCopyResources();
                    return false;
                }
                depthCopyWidth = width;
                depthCopyHeight = height;
                depthCopyFormat = srcFormat;
            }

            GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, mainTarget.frameBufferId);
            GL30.glBindFramebuffer(GL30.GL_DRAW_FRAMEBUFFER, depthCopyFbo);
            GL30.glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL11.GL_DEPTH_BUFFER_BIT, GL11.GL_NEAREST);
            return true;
        } finally {
            GL11.glBindTexture(GL11.GL_TEXTURE_2D, prevTex);
            GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, prevReadFbo);
            GL30.glBindFramebuffer(GL30.GL_DRAW_FRAMEBUFFER, prevDrawFbo);
        }
    }

    private static void destroyDepthCopyResources() {
        if (depthCopyFbo != 0) {
            GL30.glDeleteFramebuffers(depthCopyFbo);
            depthCopyFbo = 0;
        }
        if (depthCopyTex != 0) {
            GL11.glDeleteTextures(depthCopyTex);
            depthCopyTex = 0;
        }
        depthCopyWidth = 0;
        depthCopyHeight = 0;
        depthCopyFormat = 0;
    }

    private static final class BeamRenderTypes extends RenderType {

        private static float savedFogStart = 0.0f;
        private static float savedFogEnd = 1.0f;

        private static final ShaderStateShard CUSTOM_BEAM_SHADER =
                new ShaderStateShard(() -> BEAM_SHADER);

        // Screen blending (1 - (1 - src) * (1 - dst)) for post-tonemap shaderpack pass:
        // full volumetric lift against dark night sky with smooth HDR compression over already-lit grass/glass
        private static final TransparencyStateShard SCREEN_TRANSPARENCY = new TransparencyStateShard(
                "trd_floodlight_beam_screen",
                () -> {
                    RenderSystem.enableBlend();
                    RenderSystem.blendFunc(
                            GlStateManager.SourceFactor.ONE_MINUS_DST_COLOR,
                            GlStateManager.DestFactor.ONE
                    );
                },
                () -> {
                    RenderSystem.disableBlend();
                    RenderSystem.defaultBlendFunc();
                }
        );

        // Push shader fog far beyond render distance with positive span (fogEnd > fogStart avoids GLSL smoothstep NaN)
        private static final LayeringStateShard NO_FOG_STATE = new LayeringStateShard(
                "trd_floodlight_beam_no_fog",
                () -> {
                    savedFogStart = RenderSystem.getShaderFogStart();
                    savedFogEnd = RenderSystem.getShaderFogEnd();
                    RenderSystem.setShaderFogStart(1.0e8f);
                    RenderSystem.setShaderFogEnd(2.0e8f);
                },
                () -> {
                    RenderSystem.setShaderFogStart(savedFogStart);
                    RenderSystem.setShaderFogEnd(savedFogEnd);
                }
        );

        private BeamRenderTypes(String name, VertexFormat format, VertexFormat.Mode mode, int bufferSize,
                                boolean affectsCrumbling, boolean sortOnUpload, Runnable setup, Runnable clear) {
            super(name, format, mode, bufferSize, affectsCrumbling, sortOnUpload, setup, clear);
        }

        private static RenderType createVanillaCone() {
            return RenderType.create(
                    "trd_floodlight_beam_glsl_cone",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false, // Unsorted: pure GL_ONE/GL_ONE additive is order-independent (zero CPU sort overhead)
                    CompositeState.builder()
                            .setShaderState(CUSTOM_BEAM_SHADER)
                            .setTransparencyState(ADDITIVE_TRANSPARENCY) // GL_ONE, GL_ONE
                            .setWriteMaskState(COLOR_WRITE)              // NO_DEPTH_WRITE
                            .setCullState(NO_CULL)                       // Both faces visible so stepping inside cone never culls walls
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createVanillaDisc() {
            return RenderType.create(
                    "trd_floodlight_beam_glsl_disc",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(CUSTOM_BEAM_SHADER)
                            .setTransparencyState(ADDITIVE_TRANSPARENCY) // GL_ONE, GL_ONE
                            .setWriteMaskState(COLOR_WRITE)              // NO_DEPTH_WRITE
                            .setCullState(NO_CULL)                       // Perpendicular discs visible from front & behind
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createVanillaArc() {
            return RenderType.create(
                    "trd_floodlight_arc_additive",
                    DefaultVertexFormat.POSITION_COLOR,
                    VertexFormat.Mode.QUADS,
                    256,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(POSITION_COLOR_SHADER)
                            .setTransparencyState(ADDITIVE_TRANSPARENCY)
                            .setWriteMaskState(COLOR_WRITE)
                            .setCullState(NO_CULL)
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderPostVolume(boolean noDepthTest) {
            return RenderType.create(
                    noDepthTest ? "trd_floodlight_beam_analytical_volume" : "trd_floodlight_beam_analytical_volume_lequal",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false, // Single-pass back-face analytical integration with Screen blend -> order-independent
                    CompositeState.builder()
                            .setShaderState(CUSTOM_BEAM_SHADER)
                            .setTransparencyState(SCREEN_TRANSPARENCY)
                            .setWriteMaskState(COLOR_WRITE)
                            .setCullState(CULL) // Draw ONLY inward-facing back faces -> exactly 1 pixel evaluation inside & outside
                            .setDepthTestState(noDepthTest ? NO_DEPTH_TEST : LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderPostCone() {
            return RenderType.create(
                    "trd_floodlight_beam_shader_post_cone",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false, // Screen blending is associative and commutative -> order-independent (zero CPU sort)
                    CompositeState.builder()
                            .setShaderState(CUSTOM_BEAM_SHADER)
                            .setTransparencyState(SCREEN_TRANSPARENCY)
                            .setWriteMaskState(COLOR_WRITE)
                            .setCullState(NO_CULL)
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderPostDisc() {
            return RenderType.create(
                    "trd_floodlight_beam_shader_post_disc",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(CUSTOM_BEAM_SHADER)
                            .setTransparencyState(SCREEN_TRANSPARENCY)
                            .setWriteMaskState(COLOR_WRITE)
                            .setCullState(NO_CULL)
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderPostArc() {
            return RenderType.create(
                    "trd_floodlight_arc_shader_post",
                    DefaultVertexFormat.POSITION_COLOR,
                    VertexFormat.Mode.QUADS,
                    512,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(POSITION_COLOR_SHADER)
                            .setTransparencyState(SCREEN_TRANSPARENCY)
                            .setWriteMaskState(COLOR_WRITE)
                            .setCullState(NO_CULL)
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderCone(ResourceLocation texture) {
            return RenderType.create(
                    "trd_floodlight_beam_iris_cone",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(RENDERTYPE_EYES_SHADER)       // Vanilla eyes shader (no alpha<0.1 discard at AFTER_LEVEL)
                            .setTextureState(new TextureStateShard(texture, true, false))
                            .setTransparencyState(LIGHTNING_TRANSPARENCY)   // GL_SRC_ALPHA, GL_ONE: additive with texture alpha
                            .setWriteMaskState(COLOR_WRITE)                 // NO_DEPTH_WRITE
                            .setCullState(NO_CULL)                          // Both faces visible so stepping inside cone never culls walls
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLightmapState(LIGHTMAP)
                            .setOverlayState(OVERLAY)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }

        private static RenderType createShaderDisc(ResourceLocation texture) {
            return RenderType.create(
                    "trd_floodlight_beam_iris_disc",
                    DefaultVertexFormat.NEW_ENTITY,
                    VertexFormat.Mode.QUADS,
                    1536,
                    false,
                    false,
                    CompositeState.builder()
                            .setShaderState(RENDERTYPE_EYES_SHADER)       // Vanilla eyes shader (no alpha<0.1 discard at AFTER_LEVEL)
                            .setTextureState(new TextureStateShard(texture, true, false))
                            .setTransparencyState(LIGHTNING_TRANSPARENCY)   // GL_SRC_ALPHA, GL_ONE: additive with texture alpha
                            .setWriteMaskState(COLOR_WRITE)                 // NO_DEPTH_WRITE
                            .setCullState(NO_CULL)                          // Visible from front & behind
                            .setDepthTestState(LEQUAL_DEPTH_TEST)
                            .setLightmapState(LIGHTMAP)
                            .setOverlayState(OVERLAY)
                            .setLayeringState(NO_FOG_STATE)
                            .createCompositeState(false)
            );
        }
    }
}
