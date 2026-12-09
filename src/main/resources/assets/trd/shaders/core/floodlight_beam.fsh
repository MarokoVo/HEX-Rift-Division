#version 150

uniform sampler2D Sampler0;
uniform mat4 ProjMat;
uniform mat4 InvProjMat;
uniform vec4 ColorModulator;
uniform float ShaderMode;
uniform float BeamTime;
uniform float AtmosphereFactor;
uniform float DepthSoftEnabled;
uniform vec2 DepthScreenSize;
uniform vec3 CameraWorldPos;
uniform vec3 BeamApex;
uniform vec3 BeamAxis;
uniform vec4 BeamParams; // x = cosHalfAngle, y = startDist, z = endDist, w = hitSurfaceFlag
uniform vec3 BeamColor;
uniform vec4 BeamMeta;   // x = startMode, y = endMode, z = intensity, w = isNeutralFlag

in vec3 vViewPos;
in vec3 vViewNormal;
in vec3 vRelPos;
flat in vec3 vViewAxis;
in vec4 vColor;
in vec2 vUV;
flat in ivec2 vMode;

out vec4 fragColor;

float hash3(vec3 p) {
    // Periodic mod 64 matches the 256-block CameraWorldPos wrap cleanly across all scales (0.25, 0.50, 1.50)
    p = mod(p, 64.0);
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

float valueNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);

    float n000 = hash3(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash3(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash3(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash3(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash3(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash3(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash3(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash3(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);

    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

void renderAnalyticalVolume() {
    float rayLen = length(vRelPos);
    if (rayLen <= 1e-5) {
        discard;
    }
    vec3 rayDir = vRelPos / rayLen;

    // 1. Exact Euclidean scene hit distance from copied scene depth (Sampler0) via InvProjMat
    float sceneDist = 1.0e6;
    if (DepthSoftEnabled > 0.5) {
        vec2 screenUv = gl_FragCoord.xy / max(DepthScreenSize, vec2(1.0));
        float rawSceneDepth = texture(Sampler0, screenUv).r;
        if (rawSceneDepth < 0.99999) {
            vec4 clipPos = vec4(screenUv * 2.0 - 1.0, rawSceneDepth * 2.0 - 1.0, 1.0);
            vec4 sceneView = InvProjMat * clipPos;
            if (abs(sceneView.w) > 1e-6) {
                sceneDist = length(sceneView.xyz / sceneView.w);
            }
        }
    }

    // 2. Exact convex ray-frustum intersection [tEnter, tExit] on the positive cone nappe (z in [startDist, endDist])
    vec3 D = BeamAxis;
    vec3 co = -BeamApex; // Camera eye (0,0,0) relative to virtual cone apex
    float cosA = BeamParams.x;
    float startDist = BeamParams.y;
    float endDist = BeamParams.z;
    float hitSurfaceFlag = BeamParams.w;
    float segLen = max(0.05, endDist - startDist);
    float cos2 = cosA * cosA;
    float tanHalf = sqrt(max(1e-6, 1.0 - cos2)) / max(cosA, 1e-4);

    float coD = dot(co, D);
    float rdD = dot(rayDir, D);

    float slabMin;
    float slabMax;
    if (abs(rdD) > 1e-6) {
        float tA = (startDist - coD) / rdD;
        float tB = (endDist - coD) / rdD;
        slabMin = min(tA, tB);
        slabMax = max(tA, tB);
    } else {
        if (coD < startDist || coD > endDist) {
            discard;
        }
        slabMin = 0.0;
        slabMax = 1.0e6;
    }

    slabMin = max(0.0, slabMin);
    slabMax = min(sceneDist, slabMax);
    if (slabMax <= slabMin) {
        discard;
    }

    // Quadratic f(t) = A*t^2 + 2*B*t + C <= 0 on positive nappe (z(t) >= startDist > 0 everywhere on [slabMin, slabMax])
    float A = cos2 - rdD * rdD;
    float B = cos2 * dot(co, rayDir) - coD * rdD;
    float C = cos2 * dot(co, co) - coD * coD;

    float tEnter = slabMin;
    float tExit = slabMax;

    if (A > 1e-6) {
        float disc = B * B - A * C;
        if (disc <= 0.0) {
            discard;
        }
        float sq = sqrt(disc);
        float r0 = (-B - sq) / A;
        float r1 = (-B + sq) / A;
        tEnter = max(slabMin, r0);
        tExit = min(slabMax, r1);
    } else if (A < -1e-6) {
        float disc = B * B - A * C;
        if (disc > 0.0) {
            float sq = sqrt(disc);
            float rSmall = (-B + sq) / A; // Smaller root because A < 0
            float rLarge = (-B - sq) / A; // Larger root because A < 0
            float fMin = (A * slabMin + 2.0 * B) * slabMin + C;
            float fMax = (A * slabMax + 2.0 * B) * slabMax + C;
            if (fMin <= 0.0 && fMax <= 0.0) {
                tEnter = slabMin;
                tExit = slabMax;
            } else if (fMin <= 0.0) {
                tEnter = slabMin;
                tExit = min(slabMax, rSmall);
            } else if (fMax <= 0.0) {
                tEnter = max(slabMin, rLarge);
                tExit = slabMax;
            } else {
                discard;
            }
        }
    } else {
        if (abs(B) > 1e-6) {
            float tRoot = -C / (2.0 * B);
            if (B > 0.0) {
                tEnter = slabMin;
                tExit = min(slabMax, tRoot);
            } else {
                tEnter = max(slabMin, tRoot);
                tExit = slabMax;
            }
        } else if (C > 0.0) {
            discard;
        }
    }

    float pathLen = tExit - tEnter;
    if (pathLen <= 1e-4) {
        discard;
    }

    // 3. Dual-lobe Henyey-Greenstein phase function (g1 = 0.58 forward scatter + g2 = -0.15 subtle back-scatter)
    float cosTheta = dot(rayDir, D);
    float cosScatter = -cosTheta; // +1 looking toward oncoming beam, -1 looking along beam from behind
    const float g1 = 0.58;
    const float g2 = -0.15;
    float hgFwd = (1.0 - g1 * g1) / pow(max(0.05, 1.0 + g1 * g1 - 2.0 * g1 * cosScatter), 1.5);
    float hgBack = (1.0 - g2 * g2) / pow(max(0.05, 1.0 + g2 * g2 - 2.0 * g2 * cosScatter), 1.5);
    float rawPhase = 0.55 * hgFwd + 0.45 * hgBack;
    float phase = 0.62 + 1.75 * (rawPhase / (rawPhase + 1.45));

    // 4. Rich spectral color grading (zero milky/whitish washout)
    float startMode = BeamMeta.x;
    float endMode = BeamMeta.y;
    float segIntensity = BeamMeta.z;
    float isNeutral = BeamMeta.w;

    vec3 coreColor;
    vec3 haloColor;
    vec3 moteColor;
    if (isNeutral > 0.5) {
        coreColor = vec3(1.00, 0.86, 0.62);
        haloColor = vec3(1.00, 0.72, 0.36);
        moteColor = vec3(1.00, 0.90, 0.68);
    } else {
        coreColor = pow(max(BeamColor, vec3(0.001)), vec3(1.05));
        haloColor = pow(max(BeamColor, vec3(0.001)), vec3(1.38));
        moteColor = mix(coreColor, vec3(1.0, 0.96, 0.88), 0.18);
    }

    // 5. 10-step deterministic analytical path integration along [tEnter, tExit]
    const int STEPS = 10;
    float dt = pathLen / float(STEPS);
    float impactFadeLen = min(1.5, segLen * 0.40);
    float lensStartLen = max(0.05, min(0.28, segLen * 0.15));
    float reflStartLen = max(0.05, min(0.35, segLen * 0.25));
    vec3 accum = vec3(0.0);

    for (int i = 0; i < STEPS; i++) {
        float t = tEnter + (float(i) + 0.5) * dt;
        vec3 Q = co + rayDir * t;
        float z = dot(Q, D);
        float dist = max(0.0, z - startDist);
        float rCone = max(0.05, z * tanHalf);
        float rPerp2 = max(0.0, dot(Q, Q) - z * z);
        float u2 = rPerp2 / (rCone * rCone);
        if (u2 >= 1.0) {
            continue;
        }

        // Focused central core + soft outer penumbra tapering to exact 0.0 before the cone edge
        float edgeMask = smoothstep(1.0, 0.58, u2);
        float coreRad = exp(-7.2 * u2) * edgeMask;
        float haloRad = exp(-2.3 * u2) * smoothstep(1.0, 0.10, u2) * 0.44;

        // Smooth start feather (lens exit / 0.35b bounce start / seamless glass splice)
        float startFade;
        if (startMode < 0.5) {
            startFade = smoothstep(0.0, lensStartLen, dist);
        } else if (startMode < 1.5) {
            startFade = smoothstep(0.0, reflStartLen, dist);
        } else {
            startFade = 1.0;
        }

        // Smooth end feather (1.5b before hit surface / open-air sky dissolve / seamless glass splice)
        float endFade;
        if (hitSurfaceFlag > 0.5) {
            endFade = smoothstep(endDist, max(startDist, endDist - impactFadeLen), z);
        } else if (endMode < 0.5) {
            endFade = smoothstep(1.0, 0.52, clamp(dist / segLen, 0.0, 1.0));
        } else {
            endFade = 1.0;
        }

        // Beer-Lambert exponential attenuation + 1.6-block near-lens beam throat boost + geometric flux spread
        float beerLambert = exp(-0.052 * dist);
        float throat = (startMode < 0.5)
                ? (1.0 + 1.35 * exp(-dist / 0.85) * smoothstep(2.0, 0.0, dist))
                : 1.0;
        float flux = 1.0 / (rCone + 0.45);
        float camFade = smoothstep(0.15, 0.75, t);

        // Smooth 3D world-space air current wisps + delicate core-only floating dust motes (zero static/grain)
        vec3 worldPos = CameraWorldPos + rayDir * t;
        vec3 wispCoord = worldPos * 0.25 + vec3(BeamTime * 0.15, -BeamTime * 0.08, BeamTime * 0.10);
        float wisp1 = valueNoise3D(wispCoord);
        float wisp2 = valueNoise3D(worldPos * 0.50 + vec3(-BeamTime * 0.10, BeamTime * 0.12, 4.7));
        float smoothWisp = wisp1 * 0.65 + wisp2 * 0.35;
        float wispFactor = 0.84 + 0.16 * smoothWisp;

        vec3 moteCoord = worldPos * 1.50 + vec3(BeamTime * 0.07, -BeamTime * 0.10, -BeamTime * 0.05);
        float fine3DNoise = valueNoise3D(moteCoord);
        float motes = pow(fine3DNoise, 16.0) * 0.35 * coreRad;

        float weight = startFade * endFade * beerLambert * throat * flux * camFade * dt;
        vec3 sampleRgb = (coreColor * coreRad + haloColor * haloRad) * wispFactor + moteColor * motes;
        accum += sampleRgb * weight;
    }

    vec3 scaled = accum * (0.36 * phase * segIntensity * AtmosphereFactor) * ColorModulator.rgb * ColorModulator.a;
    vec3 rgb = vec3(1.0) - exp(-max(scaled, vec3(0.0)));

    float lum = max(rgb.r, max(rgb.g, rgb.b));
    if (lum < 0.0005) {
        discard;
    }

    // Subtle luminance-guarded 8-bit de-banding on dark night sky (strictly zero noise on dim tails)
    float ign = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y));
    float ditherMask = smoothstep(0.006, 0.025, lum);
    vec3 finalRgb = max(vec3(0.0), rgb + ((ign - 0.5) / 255.0) * ditherMask);
    fragColor = vec4(finalRgb, 1.0);
}

void main() {
    if (ShaderMode > 0.5) {
        renderAnalyticalVolume();
        return;
    }

    // Vanilla (shaders OFF, ShaderMode == 0.0): 100% bit-for-bit identical to main
    vec3 rgb;

    if (vMode.x == 0) {
        // Mode 0: Smooth hollow frustum shell with per-pixel Fresnel silhouette feathering (ZERO fog)
        float nLen = length(vViewNormal);
        float vLen = length(vViewPos);
        vec3 N = nLen > 1e-5 ? (vViewNormal / nLen) : vec3(0.0, 0.0, 1.0);
        vec3 V = vLen > 1e-5 ? (-vViewPos / vLen) : vec3(0.0, 0.0, 1.0);
        vec3 D = vViewAxis;
        float sinTheta = length(V - D * dot(V, D));
        float ndv = clamp(abs(dot(N, V)) / max(sinTheta, 0.28), 0.0, 1.0);
        float edge = ndv > 0.0 ? pow(ndv, 1.85) : 0.0;
        float camFade = smoothstep(0.20, 0.85, vLen);

        float t = clamp(vUV.y, 0.0, 1.0);
        // Unpack segment boundary modes from vMode.y bitmask:
        // startMode (bits 0..1): 0 = lens (soft nearFade + nearScatter), 1 = mirror, 2 = glass splice (seamless 1.0)
        // endMode   (bits 2..3): 0 = open air (cubic fade to 0 by 0.88), 1 = solid wall (smoothstep feather), 2 = glass splice
        int startMode = vMode.y & 3;
        int endMode = (vMode.y >> 2) & 3;

        float nearFade;
        float nearScatter;
        if (startMode == 0) {
            nearFade = smoothstep(0.0, 0.045, t);
            nearScatter = 1.0 + 0.35 * exp(-t * 6.5);
        } else if (startMode == 1) {
            nearFade = smoothstep(0.0, 0.025, t);
            nearScatter = 1.0;
        } else {
            // Glass continuation: zero dark seam and zero hotspot at the glass surface
            nearFade = 1.0;
            nearScatter = 1.0;
        }

        float axial;
        if (endMode == 0) {
            // Open-air beam: smooth zero-slope cubic ease-out reaching exact 0.0 by t = 0.88
            float u = clamp(t / 0.88, 0.0, 1.0);
            float inv = 1.0 - u;
            axial = nearFade * inv * inv * inv;
        } else if (endMode == 1) {
            // Obstacle-clipped beam: bright along shaft, then smoothstep end-feather to exact 0.0
            // across the final 16% so exposed clipped tips against dark sky never draw concentric arcs
            float endSoft = smoothstep(1.0, 0.84, t);
            axial = nearFade * (1.0 - 0.35 * t) * endSoft;
        } else {
            // Stained-glass splice: continuous luminous transmission right into the glass face
            axial = nearFade * (1.0 - 0.12 * t);
        }
        axial *= nearScatter;

        rgb = vColor.rgb * ColorModulator.rgb * (edge * axial * camFade * vColor.a * ColorModulator.a);
    } else {
        // Mode 1: Analytical radial Gaussian axial disc (softer profile for seamless disc overlap, ZERO fog)
        vec2 p = vUV * 2.0 - 1.0;
        float r2 = dot(p, p);
        if (r2 >= 1.0) {
            discard;
        }
        float radial = exp(-3.8 * r2) * smoothstep(1.0, 0.58, r2);
        rgb = vColor.rgb * ColorModulator.rgb * (radial * vColor.a * ColorModulator.a);
    }

    float lum = max(rgb.r, max(rgb.g, rgb.b));
    if (lum < 0.0005) {
        discard;
    }

    // Interleaved Gradient Noise (IGN) dithering eliminates 8-bit grey banding against black starry night sky
    float ign = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y));
    float ditherMask = smoothstep(0.0005, 0.005, lum);
    vec3 finalRgb = max(vec3(0.0), rgb + ((ign - 0.5) / 255.0) * ditherMask);

    fragColor = vec4(finalRgb, 1.0);
}
