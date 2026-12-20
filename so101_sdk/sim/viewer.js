import * as THREE from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import URDFLoader from "/node_modules/urdf-loader/src/URDFLoader.js";

const status = document.querySelector("output");
const canvas = document.querySelector("canvas");
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x202832);
scene.fog = new THREE.Fog(0x202832, 1.2, 2.8);
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 5);
camera.up.set(0, 0, 1);
camera.position.set(0.66, -0.88, 0.54);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0.16, 0, 0.17);
controls.maxPolarAngle = Math.PI / 2 - 0.04;
controls.enablePan = false;
controls.minZoom = 0.6;
controls.maxZoom = 3;
controls.update();
controls.saveState();
canvas.ondblclick = () => controls.reset();
window.addEventListener("message", event => {
  if (event.source === parent && /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/.test(event.origin)
      && event.data?.type === "reset-view") controls.reset();
});

const key = new THREE.DirectionalLight(0xfff4de, 2.35);
key.position.set(0.8, -0.35, 1.3);
key.castShadow = true;
Object.assign(key.shadow.camera, {left:-0.65, right:0.65, top:0.65, bottom:-0.65, near:0.1, far:3});
key.shadow.camera.updateProjectionMatrix();
key.shadow.mapSize.set(1024, 1024);
key.shadow.normalBias = 0.0008;
scene.add(key, new THREE.HemisphereLight(0xf4faff, 0xb5bfcd, 1.8));
const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8),
  new THREE.MeshStandardMaterial({color: 0x313d4d, roughness: 0.9}));
floor.position.z = -0.001;
floor.receiveShadow = true;
const grid = new THREE.GridHelper(4, 80, 0x92a8bc, 0x92a8bc);
grid.rotation.x = Math.PI / 2;
grid.material.transparent = true;
grid.material.opacity = 0.13;
scene.add(floor, grid);

function resize() {
  const aspect = innerWidth / Math.max(1, innerHeight);
  const h = Math.max(0.27, 0.32 / aspect);
  Object.assign(camera, {top:h, bottom:-h, left:-h * aspect, right:h * aspect});
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight, false);
  renderer.render(scene, camera);
}
window.addEventListener("resize", resize);
controls.addEventListener("change", () => renderer.render(scene, camera));
resize();

async function main() {
  const manager = new THREE.LoadingManager();
  let robot;
  await new Promise((resolve, reject) => {
    manager.onLoad = resolve;
    manager.onError = url => reject(new Error("Missing model asset " + url));
    new URDFLoader(manager).load("/model/arm.urdf", arm => {robot = arm;}, undefined, reject);
  });
  robot.traverse(part => {if (part.isMesh) part.castShadow = true;});
  scene.add(robot);
  let previous;
  async function update() {
    try {
      const response = await fetch("/state");
      if (!response.ok) throw new Error("State unavailable");
      const state = await response.json();
      const pose = JSON.stringify(state.joints_deg);
      if (previous !== pose) {
        for (const [name, angle] of Object.entries(state.joints_deg)) {
          robot.setJointValue(name, THREE.MathUtils.degToRad(angle));
        }
        renderer.render(scene, camera);
        previous = pose;
      }
      status.textContent = state.motion?.replaceAll("_", " ") || (state.is_neutral ? "Neutral" : "Holding pose");
      setTimeout(update, state.motion ? 24 : 100);
    } catch {
      status.textContent = "Simulator disconnected";
      setTimeout(update, 1000);
    }
  }
  await update();
}
main().catch(error => {status.textContent = error.message;});
