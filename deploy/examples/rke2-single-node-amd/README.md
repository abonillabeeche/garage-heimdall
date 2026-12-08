# Example: single-node RKE2 on an AMD Strix Halo box

This is how the author runs Garage Heimdall at home, with private details replaced (plates, names, addresses). Use it as a worked example next to the generic manifests in [`../../kubernetes`](../../kubernetes).

## The setup

- **Box:** AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S, gfx1151, 128 GB unified memory), SUSE Linux Enterprise Server with single-node **RKE2** and the AMD GPU device plugin (`amd.com/gpu`). The same box also serves a local LLM with llama.cpp.
- **Camera:** TP-Link Tapo C210 inside the garage, looking out through the door, on `stream1` (2304×1296). It has a DHCP reservation.
- **Household:** two back-in EVs whose rear plates face the camera, one nose-in EV (no plate in view), two cats.
- **Optional services:**
  - face embeddings from a Reachy Mini robot's Qdrant collection (read-only);
  - "Summarize today" by `gpt-oss-120b` on the in-cluster llama.cpp server.
- **No registry:** the image is built with Podman on the box and imported straight into RKE2's containerd.
- **Data:** a host folder (`/var/lib/garage-heimdall`) instead of a PVC. It holds state, snapshots, captures, door references and saved settings.

## Files

- `heimdall.json`: the config, loaded as ConfigMap `garage-heimdall-config`. Settings saved from the UI then live in `/data/settings.json` and override it.
- `deployment.yaml`: Namespace, Deployment (local image, hostPath, AMD GPU) and NodePort Service.

## Install

```bash
# 1. build on the box (AMD wheel index for gfx1151; gcc-c++ is needed by one wheel's build)
sudo podman build --build-arg TORCH_INDEX=https://repo.amd.com/rocm/whl/gfx1151/ \
  --build-arg EXTRA_PKGS=gcc-c++ -t localhost/garage-heimdall:rocm .

# 2. import into RKE2's containerd (no registry); about 5 minutes for the ~7 GB ROCm image
sudo podman save -o /tmp/gh.tar localhost/garage-heimdall:rocm
sudo /var/lib/rancher/rke2/bin/ctr --address /run/k3s/containerd/containerd.sock -n k8s.io images import /tmp/gh.tar
sudo rm /tmp/gh.tar

# 3. config, camera secret, workload
export KUBECONFIG=/etc/rancher/rke2/rke2.yaml
kubectl apply -f deploy/examples/rke2-single-node-amd/deployment.yaml
kubectl -n garage create configmap garage-heimdall-config \
  --from-file=heimdall.json=deploy/examples/rke2-single-node-amd/heimdall.json --dry-run=client -o yaml | kubectl apply -f -
kubectl -n garage create secret generic garage-camera \
  --from-literal=url='rtsp://USER:PASS@CAMERA-IP:554/stream1'
```

Open `http://<box>:30808`, then calibrate the door (see [docs/calibration.md](../../../docs/calibration.md)).

## Upgrade

Repeat steps 1–2, then `kubectl -n garage rollout restart deploy/garage-heimdall`. The pod restarts in about 30 s; state is kept in the host folder.

## What it costs on this box (measured)

- **CPU:** about 0.4 cores with the door closed, about 0.85 with it open (plate OCR).
- **RAM:** 3.5–4.3 GiB.
- **GPU:** about 6%.
- **Network:** about 1.4 Mbit/s in from the camera, plus about 5 Mbit/s out per open dashboard.

See the README's *Resource usage* section for the details.
