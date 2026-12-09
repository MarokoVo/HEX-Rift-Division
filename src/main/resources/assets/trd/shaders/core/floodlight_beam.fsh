#version 150

uniform sampler2D Sampler0;
uniform mat4 ProjMat;
uniform vec4 ColorModulator;
uniform float ShaderMode;
uniform float BeamTime;
uniform float AtmosphereFactor;
uniform float DepthSoftEnabled;
uniform vec2 DepthScreenSize;

in vec3 vViewPos;
in vec3 vViewNormal;
in vec3 vRelPos;
flat in vec3 vViewAxis;
in vec4 vColor;
in vec2 vUV;
flat in ivec2 vMode;

out vec4 fragColor;

float computeSmoothMist(vec3 p) {
    vec3 mp = p * 0.34;
    float w1 = sin(mp.x + BeamTime * 0.38 + cos(mp.z * 0.85 - BeamTime * 0.22));
    float w2 = cos(mp.y * 1.15 - BeamTime * 0.29 + sin(mp.x * 0.75 + mp.z * 0.65 + BeamTime * 0.19));
    float smoothMist = 0.5 + 0.25 * (w1 + w2);
    return 0.90 + 0.10 * smoothMist;
}

float computeDepthFade() {
    if (DepthSoftEnabled <= 0.5) {
        return 1.0;
    }
    vec2 screenUv = gl_FragCoord.xy / max(DepthScreenSize, vec2(1.0));
    float rawSceneDepth = texture(Sampler0, screenUv).r;
    if (rawSceneDepth >= 0.99999) {
        return 1.0;
    }
    float sceneNdcZ = rawSceneDepth * 2.0 - 1.0;
    float denom = sceneNdcZ + ProjMat[2][2];
    if (abs(denom) <= 1e-6) {
        return 1.0;
    }
    float sceneLinearZ = ProjMat[3][2] / denom;
    float fragLinearZ = -vViewPos.z;
    float depthDiff = sceneLinearZ - fragLinearZ;
    // Soft 0.90-block intersection feather eliminates hard polygon slice seams on terrain, walls & glass
    return smoothstep(0.0, 0.90, depthDiff);
}

void main() {
    float depthFade = computeDepthFade();
    if (depthFade <= 0.001) {
        discard;
    }

    vec3 rgb;

    if (vMode.x == 0) {
        // Mode 0: Collimated searchlight core + soft atmospheric haze (ZERO vanilla fog)
        float nLen = length(vViewNormal);
        float vLen = length(vViewPos);
        vec3 N = nLen > 1e-5 ? (vViewNormal / nLen) : vec3(0.0, 0.0, 1.0);
        vec3 V = vLen > 1e-5 ? (-vViewPos / vLen) : vec3(0.0, 0.0, 1.0);
        vec3 D = vViewAxis;
        float sinTheta = length(V - D * dot(V, D));
        float ndv = clamp(abs(dot(N, V)) / max(sinTheta, 0.28), 0.0, 1.0);
        float camFade = smoothstep(0.20, 0.85, vLen);

        // Balanced industrial floodlight core + soft outer atmospheric penumbra + smooth outer silhouette feather
        float core = ndv > 0.0 ? pow(ndv, 3.8) : 0.0;
        float halo = ndv > 0.0 ? pow(ndv, 1.75) * 0.34 : 0.0;
        float edgeFeather = smoothstep(0.03, 0.25, ndv);
        float coreWeight = core * 0.95 * edgeFeather;
        float haloWeight = halo * edgeFeather;

        float t = clamp(vUV.y, 0.0, 1.0);
        // Unpack segment metadata from vMode.y bitmask:
        // bits 0..1: startMode (0 = lens, 1 = reflection bounce > 0, 2 = glass splice)
        // bits 2..3: endMode   (0 = open air, 1 = solid/reflective impact hit, 2 = glass splice)
        // bits 4..14: segLen quantized to 1/16 block (up to 127.9 blocks)
        int startMode = vMode.y & 3;
        int endMode = (vMode.y >> 2) & 3;
        float segLen = max(0.05, float((vMode.y >> 4) & 2047) / 16.0);
        float distAlongSeg = t * segLen;

        // Smooth segment start: soft lens exit, 0.35-block reflection bounce feather, or seamless glass splice
        float nearFade;
        if (startMode == 0) {
            float lensStartLen = max(0.05, min(0.65, segLen * 0.12));
            nearFade = smoothstep(0.0, lensStartLen, distAlongSeg);
        } else if (startMode == 1) {
            float reflStartLen = max(0.05, min(0.35, segLen * 0.25));
            nearFade = smoothstep(0.0, reflStartLen, distAlongSeg);
        } else {
            // Glass continuation: zero dark seam and zero hotspot at the glass surface
            nearFade = 1.0;
        }

        // Smooth impact / mirror end-cap feather over the final 1.8 blocks (clamped for very short segments)
        float impactFadeLen = min(1.8, segLen * 0.45);
        float impactEndSoft = smoothstep(segLen, max(0.0, segLen - impactFadeLen), distAlongSeg);

        if (ShaderMode > 0.5) {
            // Shaderpack AFTER_LEVEL volumetric pass: HDR core-to-halo grading + smooth low-freq mist drift
            float energyFalloff = 1.0 / (1.0 + distAlongSeg * 0.14);
            float nearBoost = (startMode == 0)
                    ? (1.0 / (1.0 + distAlongSeg * 0.18))
                    : (startMode == 1 ? (0.55 / (1.0 + distAlongSeg * 0.12)) : 0.28);

            float axial;
            if (endMode == 0) {
                float tailFade = smoothstep(0.96, 0.48, t);
                float lensGain = (startMode == 0) ? 1.65 : (startMode == 1 ? 1.30 : 1.05);
                axial = nearFade * lensGain * energyFalloff * tailFade;
            } else if (endMode == 1) {
                float lensGain = (startMode == 0) ? 1.55 : (startMode == 1 ? 1.25 : 1.05);
                axial = nearFade * lensGain * energyFalloff * impactEndSoft;
            } else {
                float lensGain = (startMode == 0) ? 1.40 : 1.05;
                axial = nearFade * lensGain * (1.0 / (1.0 + distAlongSeg * 0.04));
            }

            vec3 baseColor = vColor.a > 1e-4 ? clamp(vColor.rgb / vColor.a, 0.0, 1.0) : vec3(1.0);
            float baseWeight = vColor.a * vColor.a * ColorModulator.a;
            vec3 haloColor = pow(max(baseColor, vec3(0.001)), vec3(1.18));
            vec3 coreColor = mix(baseColor, vec3(1.0, 0.98, 0.94), clamp(core * nearBoost * 0.48, 0.0, 0.68));
            vec3 gradedRadial = coreColor * coreWeight + haloColor * haloWeight;
            float mistFactor = computeSmoothMist(vRelPos);

            rgb = gradedRadial * ColorModulator.rgb * (axial * camFade * baseWeight * mistFactor * AtmosphereFactor * depthFade);
        } else {
            // Vanilla (shaders OFF): same collimated searchlight core & smooth impact/bounce feathering
            float radial = coreWeight + haloWeight;
            float nearScatter = (startMode == 0) ? (1.0 + 0.35 * exp(-distAlongSeg * 0.25)) : 1.0;

            float axial;
            if (endMode == 0) {
                float u = clamp(t / 0.90, 0.0, 1.0);
                float inv = 1.0 - u;
                axial = nearFade * inv * inv * inv;
            } else if (endMode == 1) {
                axial = nearFade * (1.0 - 0.30 * t) * impactEndSoft;
            } else {
                axial = nearFade * (1.0 - 0.12 * t);
            }
            axial *= nearScatter;

            rgb = vColor.rgb * ColorModulator.rgb * (radial * axial * camFade * vColor.a * ColorModulator.a * depthFade);
        }
    } else {
        // Mode 1: Analytical radial Gaussian axial disc matching the collimated core + soft penumbra
        vec2 p = vUV * 2.0 - 1.0;
        float r2 = dot(p, p);
        if (r2 >= 1.0) {
            discard;
        }
        float core = exp(-4.6 * r2) * smoothstep(1.0, 0.44, r2);
        float halo = exp(-1.9 * r2) * smoothstep(1.0, 0.24, r2) * 0.34;
        if (ShaderMode > 0.5) {
            vec3 baseColor = vColor.a > 1e-4 ? clamp(vColor.rgb / vColor.a, 0.0, 1.0) : vec3(1.0);
            float baseWeight = vColor.a * vColor.a * ColorModulator.a;
            vec3 haloColor = pow(max(baseColor, vec3(0.001)), vec3(1.18));
            vec3 coreColor = mix(baseColor, vec3(1.0, 0.98, 0.94), core * 0.38);
            float mistFactor = computeSmoothMist(vRelPos);
            rgb = (coreColor * core * 0.95 + haloColor * halo) * ColorModulator.rgb
                    * (baseWeight * mistFactor * AtmosphereFactor * depthFade);
        } else {
            float radial = core * 0.95 + halo;
            rgb = vColor.rgb * ColorModulator.rgb * (radial * vColor.a * ColorModulator.a * depthFade);
        }
    }

    float lum = max(rgb.r, max(rgb.g, rgb.b));
    if (lum < 0.0005) {
        discard;
    }

    vec3 finalRgb;
    if (ShaderMode > 0.5) {
        if (vMode.x == 0) {
            float ign = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y));
            float ditherMask = smoothstep(0.004, 0.018, lum);
            finalRgb = max(vec3(0.0), rgb + ((ign - 0.5) / 255.0) * ditherMask);
        } else {
            finalRgb = rgb;
        }
    } else {
        // Interleaved Gradient Noise (IGN) dithering eliminates 8-bit grey banding against black starry night sky
        float ign = fract(52.9829189 * fract(0.06711056 * gl_FragCoord.x + 0.00583715 * gl_FragCoord.y));
        float ditherMask = smoothstep(0.0005, 0.005, lum);
        finalRgb = max(vec3(0.0), rgb + ((ign - 0.5) / 255.0) * ditherMask);
    }

    fragColor = vec4(finalRgb, 1.0);
}
