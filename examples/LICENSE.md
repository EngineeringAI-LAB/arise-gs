# Licences of the example data

Each `gs.ply` in this folder is a 3D Gaussian Splatting reconstruction that we rendered and fitted from a third-party 3D model
(closed state, normalised scale, z up). The reconstruction is an adaptation of that model and stays under the model's licence,
listed below. The files in `reference/` and `preview.png` are outputs of ARISE-GS on these reconstructions.

| Example | Original model | Obtained through | Licence of the model |
|---|---|---|---|
| `lidded_bin` | "Trash Can" by Memorie, [Sketchfab](https://sketchfab.com/3d-models/928c257acd794839bc912a8df956bc7a) | Objaverse, Artiverse | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `skateboard` | "Longboard" by Nikita Kravchenko, [Sketchfab](https://sketchfab.com/3d-models/901b0f9372e043889671d4c6f6a967ac) | Objaverse, PartNeXt, Artiverse | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `coffee_table` | `tea_table009` of [ArtVIP](https://huggingface.co/datasets/x-humanoid-robomind/ArtVIP) | ArtVIP | [Apache-2.0](coffee_table/LICENSE-Apache-2.0.txt) |
| `bookcase` | HSSD model `9418cb5d4e1b7ff0ebd469e28dfdbaa99bc61f4d`, [hssd/hssd-models](https://huggingface.co/datasets/hssd/hssd-models) | ACD (S2O) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only |
| `tv_stand` | HSSD model `b52a045d6d0dc10cdc872ffc4a932a3d16f4e6e2`, [hssd/hssd-models](https://huggingface.co/datasets/hssd/hssd-models) | Artiverse | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only |

Changes made to every model: rendered from many views in its closed state and fitted as a 3D Gaussian Splatting model with
65,536 Gaussians; the original mesh, textures and part annotations are not included.

The part and joint annotations of ACD and Artiverse are not included here; the scores in `examples.csv` were computed against
them.
