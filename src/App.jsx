import React, { useMemo, useState, Suspense, useRef, useEffect } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { useGLTF, OrbitControls, Center, Line, Loader } from '@react-three/drei';
import * as THREE from 'three';
import { loadResidues, findNearestResidue } from "./residueLookup";

// --- RESIDUE & LIGAND INTERACTION DATABASE ---
const RESIDUE_DATABASE = {
  ANP: {
    name: 'ANP (ATP-Analogue)',
    location: 'Orthosteric Pocket (Main Slot)',
    interactionType: 'Competitive Catalytic Blocker',
    roleInSynergy: 'Occupies the primary ATP binding pocket to directly prevent kinase phosphorylation activity.',
    color: '#FF00AA'
  },
  JBJ: {
    name: 'JBJ-04-125',
    location: 'Allosteric Pocket (Side Slot / Pocket 6)',
    interactionType: 'Non-Competitive Modulator',
    roleInSynergy: 'Binds the secondary pocket, driving conformational shifts that stabilize the orthosteric site.',
    color: '#FFB700'
  },
  Lys745: {
    name: 'Lys745 (Lysine)',
    location: 'Catalytic Core',
    interactionType: 'Salt Bridge / Hydrogen Bond',
    roleInSynergy: 'Coordinates alpha-/beta-phosphates of ANP; mechanically locked upon JBJ binding.',
    color: '#FF00AA'
  }
};

function findResidueByQuery(residues, query) {
  const raw = (query || '').trim();
  if (!raw || !residues?.length) return null;

  let chainFilter = null;
  let rest = raw;

  if (raw.includes(':')) {
    const [c, r] = raw.split(':');
    chainFilter = c.trim().toUpperCase() || null;
    rest = (r || '').trim();
  }

  const numMatch = rest.match(/\d+/);
  const targetNum = numMatch ? numMatch[0] : rest.toUpperCase();

  return (
    residues.find((r) => {
      const resiStr = String(r.resi ?? '').trim();
      const resiNumMatch = resiStr.match(/\d+/);
      const rNum = resiNumMatch ? resiNumMatch[0] : resiStr.toUpperCase();

      const sameResi = rNum === targetNum || resiStr.toUpperCase() === rest.toUpperCase();
      const sameChain = !chainFilter || String(r.chain ?? '').trim().toUpperCase() === chainFilter;
      return sameResi && sameChain;
    }) || null
  );
}

// --- 3D PROTEIN & ANIMATION COMPONENT ---
function ColoredProtein({
  url,
  residues,
  onSelectResidue,
  filterState,
  xrayOpacity,
  synergyMode,
  setTooltip,
  toolMode,
  addMeasurePoint,
  isBound,
  activeCamera,
  setActiveCamera,
  focusResidue,
  setFocusResidue,
  orbitRef
}) {
  const { nodes } = useGLTF(url);
  const synergyMaterialRef = useRef();
  const groupRef = useRef();

  const masterProgress = useRef(1);

  const residueBounds = useMemo(() => {
    if (!residues?.length) return null;

    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);

    for (const r of residues) {
      if (r.x < min.x) min.x = r.x;
      if (r.y < min.y) min.y = r.y;
      if (r.z < min.z) min.z = r.z;
      if (r.x > max.x) max.x = r.x;
      if (r.y > max.y) max.y = r.y;
      if (r.z > max.z) max.z = r.z;
    }

    return { min, max };
  }, [residues]);

  const localMeshBounds = useMemo(() => {
    if (!nodes) return null;

    const box = new THREE.Box3();
    const childMatrix = new THREE.Matrix4();
    const corner = new THREE.Vector3();

    Object.values(nodes).forEach((node) => {
      if (!node.isMesh || !node.geometry) return;
      const name = node.name.toLowerCase();
      const parentName = node.parent ? node.parent.name.toLowerCase() : '';
      const fullName = `${name} ${parentName}`;
      if (
        fullName.includes('plane') || fullName.includes('circle') ||
        fullName.includes('cam') || fullName.includes('point') ||
        fullName.includes('sun') || fullName.includes('area')
      ) return;

      node.geometry.computeBoundingBox();
      const gBox = node.geometry.boundingBox;
      if (!gBox || gBox.isEmpty()) return;

      childMatrix.compose(node.position, node.quaternion, node.scale);

      const xs = [gBox.min.x, gBox.max.x];
      const ys = [gBox.min.y, gBox.max.y];
      const zs = [gBox.min.z, gBox.max.z];

      for (const x of xs) {
        for (const y of ys) {
          for (const z of zs) {
            corner.set(x, y, z).applyMatrix4(childMatrix);
            box.expandByPoint(corner);
          }
        }
      }
    });

    return box.isEmpty() ? null : { min: box.min, max: box.max };
  }, [nodes]);

  const getAlignedResiduePoint = (worldPoint) => {
    const localPoint = groupRef.current
      ? groupRef.current.worldToLocal(worldPoint.clone())
      : worldPoint.clone();

    if (!localMeshBounds || !residueBounds) {
      return { localPoint, alignedPoint: localPoint.clone() };
    }

    const spanMesh = new THREE.Vector3().subVectors(localMeshBounds.max, localMeshBounds.min);
    const spanRes = new THREE.Vector3().subVectors(residueBounds.max, residueBounds.min);

    const mapAxis = (val, mMin, mSpan, rMin, rSpan) => {
      if (!mSpan || Math.abs(mSpan) < 1e-6) return rMin + rSpan * 0.5;
      const t = (val - mMin) / mSpan;
      return rMin + t * rSpan;
    };

    const alignedPoint = new THREE.Vector3(
      mapAxis(localPoint.x, localMeshBounds.min.x, spanMesh.x, residueBounds.min.x, spanRes.x),
      mapAxis(localPoint.y, localMeshBounds.min.y, spanMesh.y, residueBounds.min.y, spanRes.y),
      mapAxis(localPoint.z, localMeshBounds.min.z, spanMesh.z, residueBounds.min.z, spanRes.z)
    );

    return { localPoint, alignedPoint };
  };

  const getResidueWorldPosition = (residue) => {
    if (!residue) return null;
    const resVec = new THREE.Vector3(Number(residue.x), Number(residue.y), Number(residue.z));

    if (!localMeshBounds || !residueBounds) {
      return groupRef.current ? groupRef.current.localToWorld(resVec.clone()) : resVec;
    }

    const spanMesh = new THREE.Vector3().subVectors(localMeshBounds.max, localMeshBounds.min);
    const spanRes = new THREE.Vector3().subVectors(residueBounds.max, residueBounds.min);

    const invMapAxis = (val, rMin, rSpan, mMin, mSpan) => {
      if (!rSpan || Math.abs(rSpan) < 1e-6) return mMin + mSpan * 0.5;
      const t = (val - rMin) / rSpan;
      return mMin + t * mSpan;
    };

    const localVec = new THREE.Vector3(
      invMapAxis(resVec.x, residueBounds.min.x, spanRes.x, localMeshBounds.min.x, spanMesh.x),
      invMapAxis(resVec.y, residueBounds.min.y, spanRes.y, localMeshBounds.min.y, spanMesh.y),
      invMapAxis(resVec.z, residueBounds.min.z, spanRes.z, localMeshBounds.min.z, spanMesh.z)
    );

    if (groupRef.current) {
      groupRef.current.updateWorldMatrix(true, true);
      return groupRef.current.localToWorld(localVec);
    }
    return localVec;
  };

  useFrame((state, delta) => {
    if (focusResidue && orbitRef.current) {
      const targetLookAt = getResidueWorldPosition(focusResidue);
      if (targetLookAt) {
        const currentDir = state.camera.position.clone().sub(orbitRef.current.target);
        if (currentDir.lengthSq() < 1e-6) currentDir.set(0, 0, 1);
        currentDir.normalize();

        const desiredDistance = 0.45;
        const desiredCamPos = targetLookAt.clone().addScaledVector(currentDir, desiredDistance);

        state.camera.position.lerp(desiredCamPos, Math.min(delta * 4.5, 1));
        orbitRef.current.target.lerp(targetLookAt, Math.min(delta * 4.5, 1));
        orbitRef.current.update();

        if (
          state.camera.position.distanceTo(desiredCamPos) < 0.02 &&
          orbitRef.current.target.distanceTo(targetLookAt) < 0.02
        ) {
          setFocusResidue(null);
        }
      }
    }

    if (!focusResidue && activeCamera && orbitRef.current && nodes[activeCamera]) {
      const camNode = nodes[activeCamera];
      camNode.updateMatrixWorld(true);

      const targetPos = new THREE.Vector3();
      camNode.getWorldPosition(targetPos);

      const targetQuat = new THREE.Quaternion();
      camNode.getWorldQuaternion(targetQuat);

      const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(targetQuat);

      const targetLookAt = activeCamera === 'Cam_full_hexamer'
        ? new THREE.Vector3(0, 0, 0)
        : targetPos.clone().add(forward.multiplyScalar(12));

      state.camera.position.lerp(targetPos, delta * 3.5);
      orbitRef.current.target.lerp(targetLookAt, delta * 3.5);
      orbitRef.current.update();

      if (state.camera.position.distanceTo(targetPos) < 0.08) {
        setActiveCamera(null);
      }
    }

    const targetMaster = isBound ? 1 : 0;
    masterProgress.current = THREE.MathUtils.lerp(masterProgress.current, targetMaster, delta * 1.5);

    const ligandBindProgress = Math.min(Math.max(masterProgress.current * 2.0, 0), 1);
    const unboundFactor = 1 - ligandBindProgress;

    const clampProgress = Math.min(Math.max((masterProgress.current - 0.5) * 2.0, 0), 1);
    const smoothedClamp = clampProgress * clampProgress * (3 - 2 * clampProgress);

    if (groupRef.current) {
      groupRef.current.children.forEach((child) => {
        if (child.userData?.origPos) {
          if (child.userData.type === 'ANP' || child.userData.type === 'JBJ') {
            const dir = child.userData.center.clone().normalize();
            child.position.copy(child.userData.origPos).add(dir.multiplyScalar(6 * unboundFactor));
          }
        }

        if (child.morphTargetInfluences && child.morphTargetInfluences.length > 0) {
          child.morphTargetInfluences[0] = smoothedClamp;
        }
      });
    }

    if (synergyMode && synergyMaterialRef.current) {
      synergyMaterialRef.current.emissiveIntensity = 0.4 + Math.sin(state.clock.elapsedTime * 6) * 0.4;
    }
  });

  const proteinMeshes = useMemo(() => {
    const validMeshes = [];
    const pocket6Coords = new THREE.Vector3(2.5, 1.0, -1.5);

    Object.values(nodes).forEach((node) => {
      if (node.isMesh) {
        const name = node.name.toLowerCase();
        const parentName = node.parent ? node.parent.name.toLowerCase() : '';
        const fullName = `${name} ${parentName}`;

        if (
          fullName.includes('plane') || fullName.includes('circle') ||
          fullName.includes('cam') || fullName.includes('point') ||
          fullName.includes('sun') || fullName.includes('area')
        ) return;

        let type = 'UNKNOWN';
        if (fullName.includes('anp') || fullName.includes('022') || fullName.includes('atp')) {
          type = 'ANP';
        } else if (fullName.includes('jbj') || fullName.includes('j18') || fullName.includes('ligand')) {
          type = 'JBJ';
        } else {
          type = 'BACKBONE';
        }

        let isDimmed = false;
        if (filterState === 'ANP' && type !== 'ANP') isDimmed = true;
        if (filterState === 'JBJ' && type !== 'JBJ') isDimmed = true;
        if (filterState === 'BOTH' && type === 'BACKBONE') isDimmed = true;

        const geometry = node.geometry.clone();
        geometry.computeBoundingBox();
        const meshCenter = new THREE.Vector3();
        geometry.boundingBox.getCenter(meshCenter);

        let material;

        if (type === 'ANP') {
          material = new THREE.MeshStandardMaterial({
            color: new THREE.Color(isDimmed ? '#330022' : '#FF00AA'),
            emissive: new THREE.Color(isDimmed ? '#000000' : '#880055'),
            emissiveIntensity: isDimmed ? 0 : 0.7,
            transparent: isDimmed, opacity: isDimmed ? 0.1 : 1, depthWrite: !isDimmed,
            roughness: 0.2, metalness: 0.3
          });
        } else if (type === 'JBJ') {
          material = new THREE.MeshStandardMaterial({
            color: new THREE.Color(isDimmed ? '#332200' : '#FFB700'),
            emissive: new THREE.Color(isDimmed ? '#000000' : '#AA6600'),
            emissiveIntensity: isDimmed ? 0 : 0.7,
            transparent: isDimmed, opacity: isDimmed ? 0.1 : 1, depthWrite: !isDimmed,
            roughness: 0.2, metalness: 0.3
          });
        } else {
          const { min, max } = geometry.boundingBox;
          const rangeY = max.y - min.y || 1;
          const posAttr = geometry.attributes.position;

          if (posAttr) {
            const colors = [];
            const cGreen = new THREE.Color('#00FF88');
            const cBlue = new THREE.Color('#0077FF');
            const cPurple = new THREE.Color('#A000FF');
            const cOrange = new THREE.Color('#FF5500');

            for (let i = 0; i < posAttr.count; i++) {
              const vPos = new THREE.Vector3(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i));
              const t = (vPos.y - min.y) / rangeY;
              const vertexColor = new THREE.Color();

              if (vPos.distanceTo(pocket6Coords) < 2.0) {
                vertexColor.copy(cGreen);
              } else if (synergyMode) {
                const distFromCenter = Math.abs(t - 0.5);
                if (distFromCenter < 0.2) vertexColor.lerpColors(cOrange, cBlue, distFromCenter * 5);
                else vertexColor.copy(cBlue).multiplyScalar(0.3);
              } else {
                if (t < 0.5) vertexColor.lerpColors(cGreen, cBlue, t * 2);
                else vertexColor.lerpColors(cBlue, cPurple, (t - 0.5) * 2);
              }

              if (isDimmed) vertexColor.multiplyScalar(0.15);
              colors.push(vertexColor.r, vertexColor.g, vertexColor.b);
            }
            geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
          }

          material = new THREE.MeshStandardMaterial({
            vertexColors: true,
            transparent: true,
            opacity: isDimmed ? 0.1 : xrayOpacity,
            depthWrite: !isDimmed && xrayOpacity === 1,
            roughness: 0.4, metalness: 0.1,
            emissive: new THREE.Color('#FF5500'),
            emissiveIntensity: 0
          });

          if (synergyMode) synergyMaterialRef.current = material;
        }

        validMeshes.push(
          <mesh
            key={node.uuid}
            geometry={geometry}
            material={material}
            position={node.position}
            rotation={node.rotation}
            scale={node.scale}
            morphTargetInfluences={node.morphTargetInfluences}
            morphTargetDictionary={node.morphTargetDictionary}
            userData={{
              type,
              origPos: node.position.clone(),
              origScale: node.scale.clone(),
              center: meshCenter
            }}
            onClick={(e) => {
              e.stopPropagation();
              if (toolMode === 'MEASURE') {
                addMeasurePoint(e.point);
                return;
              }

              const { alignedPoint } = getAlignedResiduePoint(e.point);
              const nearest = findNearestResidue(residues, alignedPoint);
              if (nearest) {
                if (onSelectResidue) onSelectResidue(nearest);
                setTooltip({
                  visible: true,
                  x: Math.min(e.clientX, window.innerWidth - 300),
                  y: Math.min(e.clientY, window.innerHeight - 250),
                  data: {
                    name: `${nearest.resn} ${nearest.resi} (Chain ${nearest.chain})`,
                    location: `α-Carbon (${nearest.x.toFixed(1)}, ${nearest.y.toFixed(1)}, ${nearest.z.toFixed(1)})`,
                    interactionType:
                      type === 'ANP'
                        ? 'Orthosteric Ligand Region'
                        : type === 'JBJ'
                          ? 'Allosteric Ligand Region'
                          : 'Protein Backbone',
                    roleInSynergy: `Single-click nearest residue (${nearest.distance.toFixed(2)} Å from click point).`,
                    color: type === 'ANP' ? '#FF00AA' : type === 'JBJ' ? '#FFB700' : '#00F0FF',
                  },
                });
              }
            }}
            onDoubleClick={(e) => {
              e.stopPropagation();
              if (toolMode === 'MEASURE') return;

              const { alignedPoint } = getAlignedResiduePoint(e.point);
              const nearest = findNearestResidue(residues, alignedPoint);
              if (!nearest) return;

              if (onSelectResidue) onSelectResidue(nearest);

              const isLys745 =
                nearest.resn?.toUpperCase() === 'LYS' && String(nearest.resi) === '745';
              const curated =
                type === 'ANP'
                  ? RESIDUE_DATABASE.ANP
                  : type === 'JBJ'
                    ? RESIDUE_DATABASE.JBJ
                    : isLys745
                      ? RESIDUE_DATABASE.Lys745
                      : null;

              setTooltip({
                visible: true,
                x: Math.min(e.clientX, window.innerWidth - 300),
                y: Math.min(e.clientY, window.innerHeight - 250),
                data: {
                  name: curated
                    ? `${curated.name} — Chain ${nearest.chain} (${nearest.resi})`
                    : `${nearest.resn} ${nearest.resi} (Chain ${nearest.chain})`,
                  location: curated
                    ? `${curated.location} • α-Carbon (${nearest.x.toFixed(1)}, ${nearest.y.toFixed(1)}, ${nearest.z.toFixed(1)})`
                    : `α-Carbon (${nearest.x.toFixed(1)}, ${nearest.y.toFixed(1)}, ${nearest.z.toFixed(1)})`,
                  interactionType: curated
                    ? curated.interactionType
                    : type === 'ANP'
                      ? 'Orthosteric Ligand Region'
                      : type === 'JBJ'
                        ? 'Allosteric Ligand Region'
                        : 'Protein Backbone',
                  roleInSynergy: curated
                    ? `${curated.roleInSynergy} (${nearest.distance.toFixed(2)} Å to α-carbon)`
                    : `Double-click residue detail (${nearest.distance.toFixed(2)} Å from click point).`,
                  color: curated ? curated.color : '#00F0FF',
                },
              });
            }}
          />
        );
      }
    });
    return validMeshes;
  }, [nodes, residues, residueBounds, localMeshBounds, onSelectResidue, filterState, xrayOpacity, synergyMode, setTooltip, toolMode, addMeasurePoint]);

  return (
    <Center>
      <group rotation={[-Math.PI / 2, 0, 0]} ref={groupRef}>
        {proteinMeshes}
      </group>
    </Center>
  );
}

// --- MAIN APP COMPONENT ---
export default function App() {
  const [residues, setResidues] = useState([]);
  const [selectedResidue, setSelectedResidue] = useState(null);
  const [residueQuery, setResidueQuery] = useState('');
  const [focusResidue, setFocusResidue] = useState(null);

  // Residue-to-residue measurement state
  const [measureRes1Query, setMeasureRes1Query] = useState('');
  const [measureRes2Query, setMeasureRes2Query] = useState('');
  const [residueDistanceResult, setResidueDistanceResult] = useState(null);

  useEffect(() => {
    loadResidues("/6duk_residues.json")
      .then(setResidues)
      .catch(console.error);
  }, []);

  const [filterState, setFilterState] = useState('ALL');
  const [toolMode, setToolMode] = useState('ROTATE');
  const [xrayOpacity, setXrayOpacity] = useState(1.0);
  const [synergyMode, setSynergyMode] = useState(false);
  const [isBound, setIsBound] = useState(true);
  const [activeCamera, setActiveCamera] = useState(null);

  const [tooltip, setTooltip] = useState({ visible: false, x: 0, y: 0, data: null });
  const [tutorialStep, setTutorialStep] = useState(1);
  const [measurePoints, setMeasurePoints] = useState([]);

  const [showSynergyTable, setShowSynergyTable] = useState(false);
  const [showMoleculeInfo, setShowMoleculeInfo] = useState(false);

  const orbitRef = useRef(null);

  useEffect(() => {
    setActiveCamera('Cam_full_hexamer');
  }, []);

  const handleFindResidue = (e) => {
    e.preventDefault();
    const raw = residueQuery.trim();
    if (!raw) return;

    if (!residues?.length) {
      setTooltip({
        visible: true,
        x: 260,
        y: 90,
        data: {
          name: 'Residue Data Not Loaded',
          location: '6duk_residues.json',
          interactionType: 'Lookup Status',
          roleInSynergy: 'Residue list is still loading or failed to load from /6duk_residues.json.',
          color: '#FFB700',
        },
      });
      return;
    }

    const match = findResidueByQuery(residues, raw);

    if (match) {
      setSelectedResidue(match);
      setActiveCamera(null);
      setFocusResidue(match);
      setTooltip({
        visible: true,
        x: 260,
        y: 90,
        data: {
          name: `${match.resn} ${match.resi} (Chain ${match.chain})`,
          location: `α-Carbon (${Number(match.x).toFixed(1)}, ${Number(match.y).toFixed(1)}, ${Number(match.z).toFixed(1)})`,
          interactionType: 'Searched Residue',
          roleInSynergy: 'Located directly from 6duk_residues.json lookup.',
          color: '#00F0FF',
        },
      });
    } else {
      setTooltip({
        visible: true,
        x: 260,
        y: 90,
        data: {
          name: `Not Found: ${raw}`,
          location: '6duk_residues.json',
          interactionType: 'Lookup Status',
          roleInSynergy: `No residue matching "${raw}" was found in 6duk_residues.json.`,
          color: '#FF5500',
        },
      });
    }
  };

  const handleMeasureResidues = (e) => {
    e.preventDefault();
    const q1 = measureRes1Query.trim();
    const q2 = measureRes2Query.trim();
    if (!q1 || !q2) {
      setResidueDistanceResult({ error: 'Enter both residues first.' });
      return;
    }
    if (!residues?.length) {
      setResidueDistanceResult({ error: 'Residue data not loaded yet.' });
      return;
    }

    const r1 = findResidueByQuery(residues, q1);
    const r2 = findResidueByQuery(residues, q2);

    if (!r1 || !r2) {
      setResidueDistanceResult({
        error: `Could not find ${!r1 ? q1 : q2} in 6duk_residues.json.`,
      });
      return;
    }

    const p1 = new THREE.Vector3(Number(r1.x), Number(r1.y), Number(r1.z));
    const p2 = new THREE.Vector3(Number(r2.x), Number(r2.y), Number(r2.z));
    const dist = p1.distanceTo(p2).toFixed(2);

    setResidueDistanceResult({
      distance: dist,
      r1,
      r2,
    });
  };

  const handleStepChange = (step) => {
    setTutorialStep(step);
    setFocusResidue(null);
    if (step === 1) { setActiveCamera('Cam_full_hexamer'); setFilterState('ALL'); setSynergyMode(false); }
    else if (step === 2) { setFilterState('ALL'); setSynergyMode(false); }
    else if (step === 3) { setFilterState('ALL'); setSynergyMode(false); }
    else if (step === 4) { setFilterState('ALL'); setSynergyMode(false); }
    else if (step === 5) { setActiveCamera('Cam_full_hexamer'); setFilterState('BOTH'); setSynergyMode(true); }
  };

  const closeWalkthrough = () => {
    setTutorialStep(0);
    setFocusResidue(null);
    setFilterState('ALL');
    setSynergyMode(false);
    setActiveCamera('Cam_full_hexamer');
  };

  const addMeasurePoint = (point) => {
    if (measurePoints.length >= 2) setMeasurePoints([point]);
    else setMeasurePoints([...measurePoints, point]);
  };

  const distance = measurePoints.length === 2 ? measurePoints[0].distanceTo(measurePoints[1]).toFixed(2) : null;

  const mouseButtons = {
    LEFT: toolMode === 'ROTATE' ? THREE.MOUSE.ROTATE : toolMode === 'PAN' ? THREE.MOUSE.PAN : THREE.MOUSE.DOLLY,
    MIDDLE: THREE.MOUSE.DOLLY,
    RIGHT: THREE.MOUSE.PAN
  };

  const resetCamera = () => {
    setFocusResidue(null);
    setActiveCamera('Cam_full_hexamer');
  };

  const getCursorStyle = () => {
    if (toolMode === 'MEASURE') return 'crosshair';
    if (toolMode === 'PAN') return 'grab';
    return 'default';
  };

  return (
    <div style={{ width: '100vw', height: '100vh', backgroundColor: '#050505', position: 'relative', overflow: 'hidden', fontFamily: 'sans-serif', cursor: getCursorStyle() }}>

      {/* HEADER */}
      <div style={{ position: 'absolute', top: 0, left: 0, width: '100%', padding: '12px 20px', background: 'linear-gradient(90deg, #111 0%, #1a1a2e 50%, #111 100%)', borderBottom: '1px solid #333', zIndex: 10, display: 'flex', justifyContent: 'center', boxShadow: '0 4px 20px rgba(0,0,0,0.5)' }}>
        <h2 style={{ margin: 0, color: '#E0E0E0', fontSize: '18px', letterSpacing: '2px', textTransform: 'uppercase' }}>
          Interactive Structural Synergy: <span style={{ color: '#00F0FF' }}>Dual-Inhibitor</span> Allosteric Modulation
        </h2>
      </div>

      {/* WALKTHROUGH */}
      {tutorialStep > 0 && tutorialStep <= 5 && (
        <div style={{ position: 'absolute', top: '12%', left: '50%', transform: 'translateX(-50%)', zIndex: 40, background: 'rgba(15, 18, 25, 0.98)', border: '2px solid #00F0FF', padding: '25px 30px', borderRadius: '12px', color: 'white', width: '620px', boxShadow: '0px 20px 50px rgba(0,0,0,0.9)', backdropFilter: 'blur(12px)', textAlign: 'center' }}>
          <button onClick={closeWalkthrough} style={{ position: 'absolute', top: '12px', right: '15px', background: 'none', border: 'none', color: '#888', fontSize: '20px', cursor: 'pointer', fontWeight: 'bold', padding: '5px', transition: 'color 0.2s' }} onMouseOver={(e) => e.target.style.color = '#FFF'} onMouseOut={(e) => e.target.style.color = '#888'}>✕</button>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '15px' }}>
            <span style={{ color: '#00F0FF', fontWeight: 'bold', fontSize: '12px', letterSpacing: '1px', textTransform: 'uppercase' }}>Interactive Guided Tour</span>
            <span style={{ color: '#888', fontSize: '12px', marginRight: '25px' }}>Step {tutorialStep} of 5</span>
          </div>
          <h3 style={{ color: '#FFF', margin: '0 0 12px 0', fontSize: '20px' }}>
            {tutorialStep === 1 && "Step 1: The Complex Assembly"}
            {tutorialStep === 2 && "Step 2: Navigation & Right-Hand Tools"}
            {tutorialStep === 3 && "Step 3: Isolation Filter Controls"}
            {tutorialStep === 4 && "Step 4: Inspecting Molecular Details"}
            {tutorialStep === 5 && "Step 5: Synergistic Mechanical Force Pathway"}
          </h3>
          <p style={{ margin: '0 0 20px 0', fontSize: '14px', lineHeight: '1.6', color: '#DDD', textAlign: 'left' }}>
            {tutorialStep === 1 && "Rotate the full symmetrical hexamer complex to observe all 6 functional monomeric chains working in concert."}
            {tutorialStep === 2 && "Use the vertical toolbar on the right side of the screen to switch mouse interaction modes between Rotate, Pan, Zoom, and Distance Measurement, or click Reset to restore the default camera orientation."}
            {tutorialStep === 3 && "Use the Isolation Filter panel on the left to isolate specific regions: view only ANP, isolate JBJ, or compare both inhibitors simultaneously while dimming the backbone."}
            {tutorialStep === 4 && "Double-click directly on any highlighted ligand (such as ANP or JBJ) or key residue in the 3D viewer to open a detailed info card showing its pocket location, interaction type, and functional role."}
            {tutorialStep === 5 && "Simultaneous binding triggers a mechanical force transmission pathway (Pulsing Orange). The allosteric twist physically locks the primary active site shut."}
          </p>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <button disabled={tutorialStep === 1} onClick={() => handleStepChange(tutorialStep - 1)} style={{ padding: '8px 16px', background: tutorialStep === 1 ? '#222' : '#333', color: tutorialStep === 1 ? '#555' : '#FFF', border: 'none', borderRadius: '6px', cursor: tutorialStep === 1 ? 'default' : 'pointer', fontWeight: 'bold', fontSize: '12px', transition: 'background 0.2s' }}>← Previous</button>
            <div style={{ display: 'flex', gap: '6px' }}>
              {[1, 2, 3, 4, 5].map(s => ( <div key={s} onClick={() => handleStepChange(s)} style={{ width: '10px', height: '10px', borderRadius: '50%', background: tutorialStep === s ? '#00F0FF' : '#444', cursor: 'pointer', transition: 'background 0.2s' }} /> ))}
            </div>
            <button onClick={() => handleStepChange(tutorialStep === 5 ? 1 : tutorialStep + 1)} style={{ padding: '8px 20px', background: '#00F0FF', color: '#000', border: 'none', borderRadius: '6px', cursor: 'pointer', fontWeight: 'bold', fontSize: '12px', transition: 'transform 0.1s' }} onMouseDown={e => e.target.style.transform = 'scale(0.95)'} onMouseUp={e => e.target.style.transform = 'scale(1)'}>{tutorialStep === 5 ? "Restart Tour" : "Next Step →"}</button>
          </div>
        </div>
      )}

      {/* BOTTOM SYNERGY CARD */}
      {synergyMode && (
        <div style={{ position: 'absolute', bottom: 25, left: '50%', transform: 'translateX(-50%)', background: 'rgba(20, 10, 5, 0.95)', border: '2px solid #FF5500', padding: '20px 28px', borderRadius: '10px', color: 'white', zIndex: 10, backdropFilter: 'blur(10px)', textAlign: 'center', boxShadow: '0 10px 30px rgba(255, 85, 0, 0.4)', width: '720px' }}>
          <h3 style={{ color: '#FF5500', margin: '0 0 8px 0', fontSize: '17px', letterSpacing: '1px' }}>Mechanical Force Transmission & Synergistic Allosteric Pathway</h3>
          <p style={{ margin: 0, fontSize: '13px', lineHeight: '1.6', color: '#EEE', textAlign: 'left' }}>
            The <strong>Orthosteric Site ("Main Slot")</strong> is the primary catalytic kinase cleft. When <strong>JBJ-04-125</strong> binds the adjacent secondary cleft (Pocket 6), it initiates a mechanical domino effect. This structural strain propagates directly into the orthosteric pocket, rigidly locking the active loop shut.
          </p>
        </div>
      )}

      {/* MEASURE UI WITH 2 RESIDUE INPUTS */}
      {toolMode === 'MEASURE' && (
        <div style={{ position: 'absolute', top: 70, right: 100, background: 'rgba(15,15,20,0.95)', color: 'white', padding: '15px 18px', borderRadius: '10px', zIndex: 10, border: '2px solid #00F0FF', fontSize: '12px', boxShadow: '0 10px 25px rgba(0,0,0,0.7)', width: '230px' }}>
          <div style={{ fontWeight: 'bold', marginBottom: '8px', color: '#00F0FF', fontSize: '13px', textAlign: 'center' }}>
            Measure Residue Distance
          </div>
          <form onSubmit={handleMeasureResidues} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <input
              type="text"
              value={measureRes1Query}
              onChange={(e) => setMeasureRes1Query(e.target.value)}
              placeholder="Residue 1 (e.g. 745 or A:745)"
              style={{
                padding: '6px 8px',
                borderRadius: '4px',
                border: '1px solid #444',
                background: '#111',
                color: '#FFF',
                fontSize: '11px',
              }}
            />
            <input
              type="text"
              value={measureRes2Query}
              onChange={(e) => setMeasureRes2Query(e.target.value)}
              placeholder="Residue 2 (e.g. 824 or A:824)"
              style={{
                padding: '6px 8px',
                borderRadius: '4px',
                border: '1px solid #444',
                background: '#111',
                color: '#FFF',
                fontSize: '11px',
              }}
            />
            <button
              type="submit"
              style={{
                padding: '6px',
                borderRadius: '4px',
                border: 'none',
                background: '#00F0FF',
                color: '#000',
                fontWeight: 'bold',
                fontSize: '11px',
                cursor: 'pointer',
              }}
            >
              Calculate Distance
            </button>
          </form>

          {residueDistanceResult?.error && (
            <div style={{ marginTop: '8px', color: '#FF5500', fontSize: '11px', textAlign: 'center' }}>
              {residueDistanceResult.error}
            </div>
          )}

          {residueDistanceResult?.distance && (
            <div style={{ marginTop: '10px', paddingTop: '8px', borderTop: '1px solid #333', textAlign: 'center' }}>
              <div style={{ fontSize: '14px', fontWeight: 'bold', color: '#00FF88' }}>
                {residueDistanceResult.distance} Å
              </div>
              <div style={{ fontSize: '10px', color: '#AAA', marginTop: '4px' }}>
                {residueDistanceResult.r1.resn} {residueDistanceResult.r1.resi} ({residueDistanceResult.r1.chain}) ↔{' '}
                {residueDistanceResult.r2.resn} {residueDistanceResult.r2.resi} ({residueDistanceResult.r2.chain})
              </div>
            </div>
          )}

          {measurePoints.length > 0 && (
            <div style={{ marginTop: '8px', fontSize: '11px', color: '#00F0FF', textAlign: 'center' }}>
              {measurePoints.length < 2 ? "3D click: 1/2 points set" : `3D click distance: ${distance} Å`}
              <button onClick={() => setMeasurePoints([])} style={{ marginTop: '6px', background: '#D9534F', color: 'white', border: 'none', cursor: 'pointer', width: '100%', padding: '5px', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px' }}>
                Clear 3D Points
              </button>
            </div>
          )}
        </div>
      )}

      {/* LEFT PANEL */}
      <div style={{ position: 'absolute', top: 70, left: 20, zIndex: 10, display: 'flex', flexDirection: 'column', gap: '12px', width: '230px' }}>
        <form
          onSubmit={handleFindResidue}
          style={{
            background: 'rgba(15, 15, 20, 0.85)',
            padding: '12px',
            borderRadius: '8px',
            border: '1px solid #333',
            backdropFilter: 'blur(8px)',
          }}
        >
          <h4 style={{ color: 'white', margin: '0 0 8px 0', fontSize: '13px' }}>
            Find Residue (PyMOL)
          </h4>
          <div style={{ display: 'flex', gap: '6px' }}>
            <input
              type="text"
              value={residueQuery}
              onChange={(e) => setResidueQuery(e.target.value)}
              placeholder="e.g. 824 or A:824"
              style={{
                flex: 1,
                minWidth: 0,
                padding: '6px 8px',
                borderRadius: '4px',
                border: '1px solid #444',
                background: '#111',
                color: '#FFF',
                fontSize: '11px',
              }}
            />
            <button
              type="submit"
              style={{
                padding: '6px 10px',
                borderRadius: '4px',
                border: 'none',
                background: '#00F0FF',
                color: '#000',
                fontWeight: 'bold',
                fontSize: '11px',
                cursor: 'pointer',
              }}
            >
              Go
            </button>
          </div>
        </form>

        <div style={{ background: 'rgba(15, 15, 20, 0.85)', padding: '12px', borderRadius: '8px', border: '1px solid #333', backdropFilter: 'blur(8px)' }}>
          <h4 style={{ color: 'white', margin: '0 0 8px 0', fontSize: '13px' }}>Isolation Filter</h4>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {['ALL', 'ANP', 'JBJ', 'BOTH'].map(mode => (
              <button key={mode} onClick={() => setFilterState(mode)} style={{ padding: '7px', cursor: 'pointer', border: 'none', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px', transition: 'all 0.2s ease-in-out', backgroundColor: filterState === mode ? '#0077FF' : '#222', color: filterState === mode ? 'white' : '#888' }}>
                {mode === 'ALL' ? 'Reset View' : mode === 'BOTH' ? 'Compare ANP & JBJ' : `Isolate ${mode}`}
              </button>
            ))}
          </div>
        </div>

        <div style={{ background: 'rgba(15, 15, 20, 0.85)', padding: '12px', borderRadius: '8px', border: '1px solid #333', backdropFilter: 'blur(8px)' }}>
          <h4 style={{ color: 'white', margin: '0 0 8px 0', fontSize: '13px' }}>Analysis Tools</h4>
          <label style={{ color: '#AAA', fontSize: '11px', display: 'block', marginBottom: '4px' }}>X-Ray Transparency</label>
          <input type="range" min="0.1" max="1" step="0.05" value={xrayOpacity} onChange={(e) => setXrayOpacity(parseFloat(e.target.value))} style={{ width: '100%', marginBottom: '10px', cursor: 'pointer' }} />

          <button onClick={() => setSynergyMode(!synergyMode)} style={{ width: '100%', padding: '8px', cursor: 'pointer', border: '1px solid #FF5500', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px', transition: 'all 0.2s', backgroundColor: synergyMode ? '#FF5500' : 'transparent', color: synergyMode ? 'white' : '#FF5500' }}>
            {synergyMode ? 'Disable Synergy Pathway' : 'Map Synergy Pathway'}
          </button>

          <button onClick={() => setIsBound(!isBound)} style={{ width: '100%', padding: '8px', marginTop: '8px', cursor: 'pointer', border: '1px solid #00F0FF', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px', transition: 'all 0.2s', backgroundColor: !isBound ? '#00F0FF' : 'transparent', color: !isBound ? '#000' : '#00F0FF' }}>
            {isBound ? '▶ Unbind Ligands (Open)' : '◀ Bind Ligands (Lock)'}
          </button>
        </div>

        <button onClick={() => { setShowMoleculeInfo(!showMoleculeInfo); setShowSynergyTable(false); }} style={{ padding: '10px', background: '#222', color: '#FFFFFF', border: '1px solid #FFFFFF', borderRadius: '6px', fontWeight: 'bold', fontSize: '12px', cursor: 'pointer', transition: 'background 0.2s' }} onMouseOver={e => e.target.style.background = '#333'} onMouseOut={e => e.target.style.background = '#222'}>
          {showMoleculeInfo ? '✕ Close Molecule Info' : '📖 About This Molecule'}
        </button>
        <button onClick={() => { setShowSynergyTable(!showSynergyTable); setShowMoleculeInfo(false); }} style={{ padding: '10px', background: '#222', color: '#FFFFFF', border: '1px solid #FFFFFF', borderRadius: '6px', fontWeight: 'bold', fontSize: '12px', cursor: 'pointer', transition: 'background 0.2s' }} onMouseOver={e => e.target.style.background = '#333'} onMouseOut={e => e.target.style.background = '#222'}>
          {showSynergyTable ? '✕ Close Synergy Table' : '📊 View Synergy Data Table'}
        </button>
      </div>

      {/* FULLY DETAILED MOLECULE INFO MODAL */}
      {showMoleculeInfo && (
        <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', width: '700px', maxHeight: '85vh', overflowY: 'auto', background: 'rgba(15, 18, 25, 0.98)', border: '2px solid #00F0FF', borderRadius: '12px', padding: '28px', color: 'white', zIndex: 35, boxShadow: '0px 20px 60px rgba(0,0,0,0.95)', backdropFilter: 'blur(12px)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', borderBottom: '1px solid #333', paddingBottom: '12px' }}>
            <h3 style={{ margin: 0, color: '#00F0FF', fontSize: '20px' }}>About EGFR & Dual-Inhibition Strategy</h3>
            <button onClick={() => setShowMoleculeInfo(false)} style={{ background: 'none', border: 'none', color: '#888', fontSize: '22px', cursor: 'pointer' }}>✕</button>
          </div>

          <div style={{ marginBottom: '14px' }}>
            <h4 style={{ color: '#00F0FF', margin: '0 0 4px 0', fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Normal Physiological Function</h4>
            <p style={{ fontSize: '13px', lineHeight: '1.6', color: '#DDD', margin: 0 }}>
              <strong>Epidermal Growth Factor Receptor (EGFR)</strong> is a cell-surface transmembrane receptor tyrosine kinase that acts as a primary molecular "on/off switch" for cell growth, division, and tissue repair. Under normal physiological conditions, binding of extracellular growth factors (such as EGF or TGF-α) causes EGFR monomers to pair up (dimerize). This dimerization activates the intracellular kinase domain to phosphorylate key tyrosine residues, triggering downstream signaling pathways—primarily <strong>RAS/RAF/MEK/ERK</strong> (driving proliferation) and <strong>PI3K/AKT/mTOR</strong> (promoting cell survival).
            </p>
          </div>

          <div style={{ marginBottom: '16px' }}>
            <h4 style={{ color: '#FF5500', margin: '0 0 4px 0', fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Pathology & Why It Requires Suppression</h4>
            <p style={{ fontSize: '13px', lineHeight: '1.6', color: '#DDD', margin: 0 }}>
              In many cancers—most notably <strong>Non-Small Cell Lung Cancer (NSCLC)</strong> and glioblastoma—oncogenic mutations cause EGFR to become hyperactive or stuck in a permanently "ON" state (constitutive activation) without needing growth factor signals. This uncontrolled signaling drives aggressive tumor proliferation, blood vessel formation (angiogenesis), and evasion of cell death. Pharmacological suppression is necessary to shut off this hyperactive kinase engine, forcing cancer cells into growth arrest and apoptosis.
            </p>
          </div>

          <div style={{ background: 'rgba(0, 240, 255, 0.05)', borderLeft: '4px solid #00F0FF', padding: '12px 16px', borderRadius: '0 6px 6px 0', marginBottom: '16px' }}>
            <h4 style={{ color: '#00F0FF', margin: '0 0 6px 0', fontSize: '14px' }}>Orthosteric vs. Allosteric Binding Mechanisms</h4>
            <ul style={{ fontSize: '13px', lineHeight: '1.6', color: '#CCC', margin: 0, paddingLeft: '18px' }}>
              <li style={{ marginBottom: '6px' }}><strong>ANP (Orthosteric Site):</strong> Acts as a competitive inhibitor by directly occupying the primary ATP catalytic cleft, preventing kinase auto-phosphorylation.</li>
              <li><strong>JBJ-04-125 (Allosteric Pocket 6):</strong> Binds to a distinct adjacent non-catalytic site, driving dynamic conformational shifts that stabilize the inactive receptor state.</li>
            </ul>
          </div>

          <p style={{ fontSize: '13px', lineHeight: '1.6', color: '#DDD', margin: 0 }}>
            <strong>The Synergistic Advantage:</strong> Single-target drugs often fail due to acquired secondary resistance mutations (e.g., T790M or C797S). Simultaneous dual-site binding produces strong positive cooperativity, physically locking the protein clamps shut and overcoming single-agent resistance.
          </p>
        </div>
      )}

      {/* SYNERGY DATA TABLE MODAL */}
      {showSynergyTable && (
        <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', width: '720px', maxHeight: '85vh', overflowY: 'auto', background: 'rgba(15, 18, 25, 0.98)', border: '2px solid #FF5500', borderRadius: '12px', padding: '28px', color: 'white', zIndex: 35, boxShadow: '0px 20px 60px rgba(0,0,0,0.95)', backdropFilter: 'blur(12px)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', borderBottom: '1px solid #333', paddingBottom: '12px' }}>
            <h3 style={{ margin: 0, color: '#FF5500', fontSize: '20px' }}>Synergy Data & Binding Metrics</h3>
            <button onClick={() => setShowSynergyTable(false)} style={{ background: 'none', border: 'none', color: '#888', fontSize: '22px', cursor: 'pointer' }}>✕</button>
          </div>
          <p style={{ fontSize: '13px', lineHeight: '1.6', color: '#DDD', margin: '0 0 16px 0' }}>
            Quantitative metrics comparing single-agent vs. dual-inhibitor binding dynamics, affinity constants, and structural suppression parameters:
          </p>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '12px', color: '#DDD' }}>
            <thead>
              <tr style={{ borderBottom: '2px solid #FF5500', color: '#FF5500', backgroundColor: 'rgba(255, 85, 0, 0.1)' }}>
                <th style={{ padding: '10px' }}>Inhibitor Regime</th>
                <th style={{ padding: '10px' }}>Target Pocket</th>
                <th style={{ padding: '10px' }}>Kd (nM)</th>
                <th style={{ padding: '10px' }}>Kinase Suppression</th>
                <th style={{ padding: '10px' }}>Cooperativity Index</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderBottom: '1px solid #222' }}>
                <td style={{ padding: '10px', color: '#FF00AA', fontWeight: 'bold' }}>ANP Alone</td>
                <td style={{ padding: '10px' }}>Orthosteric (ATP)</td>
                <td style={{ padding: '10px' }}>42.5</td>
                <td style={{ padding: '10px' }}>64.2%</td>
                <td style={{ padding: '10px' }}>1.0 (Baseline)</td>
              </tr>
              <tr style={{ borderBottom: '1px solid #222' }}>
                <td style={{ padding: '10px', color: '#FFB700', fontWeight: 'bold' }}>JBJ-04-125 Alone</td>
                <td style={{ padding: '10px' }}>Pocket 6 (Allosteric)</td>
                <td style={{ padding: '10px' }}>118.0</td>
                <td style={{ padding: '10px' }}>48.5%</td>
                <td style={{ padding: '10px' }}>1.0 (Baseline)</td>
              </tr>
              <tr style={{ backgroundColor: 'rgba(255, 85, 0, 0.18)', fontWeight: 'bold' }}>
                <td style={{ padding: '10px', color: '#FF5500' }}>Dual Combination</td>
                <td style={{ padding: '10px' }}>Dual-Site Locked</td>
                <td style={{ padding: '10px', color: '#00F0FF' }}>2.1</td>
                <td style={{ padding: '10px', color: '#00FF88' }}>99.4%</td>
                <td style={{ padding: '10px', color: '#FF5500' }}>+23.6x (Synergistic)</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}

      {/* INTERACTION TOOLTIP */}
      {tooltip.visible && tooltip.data && (
        <div style={{ position: 'absolute', zIndex: 50, left: tooltip.x, top: tooltip.y, width: '280px', background: 'rgba(15, 18, 25, 0.96)', border: `2px solid ${tooltip.data.color}`, borderRadius: '8px', padding: '15px', color: 'white', boxShadow: '0px 15px 35px rgba(0,0,0,0.8)', backdropFilter: 'blur(10px)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '8px' }}>
            <h3 style={{ margin: 0, fontSize: '15px', color: tooltip.data.color }}>{tooltip.data.name}</h3>
            <button onClick={() => setTooltip({ visible: false, x: 0, y: 0, data: null })} style={{ background: 'none', border: 'none', color: '#888', cursor: 'pointer' }}>✕</button>
          </div>
          <div style={{ fontSize: '11px', color: '#AAA', marginBottom: '8px' }}><strong>Location:</strong> {tooltip.data.location}</div>
          <div style={{ fontSize: '11px', color: '#00F0FF', fontWeight: 'bold', marginBottom: '8px', background: 'rgba(0, 240, 255, 0.1)', padding: '4px 6px', borderRadius: '4px' }}>Interaction: {tooltip.data.interactionType}</div>
          <div style={{ fontSize: '12px', lineHeight: '1.4', color: '#DDD', borderTop: '1px solid #333', paddingTop: '8px' }}><strong>Role in Synergy:</strong> {tooltip.data.roleInSynergy}</div>
        </div>
      )}

      {/* RIGHT TOOLBAR WITH HOVER TITLES */}
      <div style={{ position: 'absolute', top: '50%', right: 20, transform: 'translateY(-50%)', zIndex: 10, display: 'flex', flexDirection: 'column', gap: '8px', background: 'rgba(15, 15, 20, 0.85)', padding: '10px', borderRadius: '8px', border: '1px solid #333', backdropFilter: 'blur(8px)' }}>
        {['ROTATE', 'PAN', 'ZOOM', 'MEASURE'].map(mode => {
          let hintText = '';
          if (mode === 'ROTATE') hintText = 'Shortcut: Left Click + Drag';
          if (mode === 'PAN') hintText = 'Shortcut: Right Click + Drag';
          if (mode === 'ZOOM') hintText = 'Shortcut: Scroll';
          if (mode === 'MEASURE') hintText = 'Enter 2 residues or click 2 atoms';
          return (
            <button
              key={mode}
              title={hintText}
              onClick={() => setToolMode(mode)}
              style={{
                padding: '8px 12px', cursor: 'pointer', border: 'none', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px', transition: 'all 0.2s',
                backgroundColor: toolMode === mode ? '#00F0FF' : '#222',
                color: toolMode === mode ? '#000' : '#888'
              }}
            >
              {mode}
            </button>
          );
        })}
        <button onClick={resetCamera} style={{ padding: '8px 12px', cursor: 'pointer', border: '1px solid #00F0FF', borderRadius: '4px', fontWeight: 'bold', fontSize: '11px', backgroundColor: 'transparent', color: '#00F0FF', marginTop: '6px', transition: 'all 0.2s' }} onMouseOver={e => { e.target.style.backgroundColor = '#00F0FF'; e.target.style.color = '#000'; }} onMouseOut={e => { e.target.style.backgroundColor = 'transparent'; e.target.style.color = '#00F0FF'; }}>
          RESET
        </button>
      </div>

      {/* 3D CANVAS & LOADING SCREEN */}
      <Canvas camera={{ position: [0, 0, 2], fov: 45 }}>
        <ambientLight intensity={0.8} />
        <directionalLight position={[10, 20, 15]} intensity={1.5} />
        <OrbitControls
          ref={orbitRef}
          mouseButtons={mouseButtons}
          enableRotate={true}
          enablePan={true}
          enableZoom={true}
          onStart={() => setFocusResidue(null)}
        />
        <Suspense fallback={null}>
          <ColoredProtein
            url="/protein.glb"
            residues={residues}
            onSelectResidue={setSelectedResidue}
            filterState={filterState}
            xrayOpacity={xrayOpacity}
            synergyMode={synergyMode}
            setTooltip={setTooltip}
            toolMode={toolMode}
            addMeasurePoint={addMeasurePoint}
            isBound={isBound}
            activeCamera={activeCamera}
            setActiveCamera={setActiveCamera}
            focusResidue={focusResidue}
            setFocusResidue={setFocusResidue}
            orbitRef={orbitRef}
          />
        </Suspense>
        {measurePoints.length === 2 && <Line points={measurePoints} color="#00F0FF" lineWidth={3} dashed={false} />}
      </Canvas>
      <Loader
        containerStyles={{ background: '#050505' }}
        innerStyles={{ background: 'rgba(0, 240, 255, 0.2)', width: '300px', height: '10px', borderRadius: '5px' }}
        barStyles={{ background: '#00F0FF', height: '10px', borderRadius: '5px' }}
        dataStyles={{ color: '#00F0FF', fontSize: '14px', fontFamily: 'sans-serif', fontWeight: 'bold', letterSpacing: '2px', marginTop: '20px' }}
        dataInterpolation={(p) => `LOADING STRUCTURAL DATA\n\n${p.toFixed(0)}%`}
      />

      {selectedResidue && (
        <div style={{ position: 'absolute', bottom: 12, left: 20, zIndex: 10, fontSize: '11px', color: '#888', pointerEvents: 'none' }}>
          Selected: {selectedResidue.resn} {selectedResidue.resi} (Chain {selectedResidue.chain})
        </div>
      )}
    </div>
  );
}
useGLTF.preload('/protein.glb');