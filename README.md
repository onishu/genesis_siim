# genesis_siim

布やタオルなど、変形する物体のシミュレーションを置く場所です。剛体の把持、コンベア、ペグインホールは MuJoCo 側（[mujoco_sim](https://github.com/onishu/mujoco_sim)）で通しています。

ロボット構成は MuJoCo 側と揃えます。

- ロボットは Franka Research 3 の単腕。双腕はそのあと。
- グリッパは Robotiq 2F-85。Menagerie のモデルをフランジ `fr3v2_link8` に固定する。
- カメラはロボット左右の俯瞰 2 台（垂直 42°）と、手首のハンドカメラ 1 台（垂直 58°）。解像度は 640×480。
- 言語指示はまだ付けない。

モデル本体は `mujoco_sim` の Menagerie 取得先を読みます。先にそちらで `python scripts/fetch_assets.py` を実行しておきます。

## 環境

Python 3.12。PyTorch は CUDA 12.6 のホイールを先に入れます。このマシンのドライバは 565 なので、CUDA 12.8 向けのホイールは使いません。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## タオルを台に落とす

40 cm × 28 cm の布を作業台の上から落とし、腕は関節目標で一度引いてから戻します。布を掴んだり畳んだりはまだしません。

```bash
python scripts/drape_towel.py
```

映像は `outputs/drape_towel/` に出ます。布が台の上に残らない、または腕がほとんど動かないと異常終了します。

このマシンでは、布は高さ 22 cm から台の上（約 4 mm）まで落ち、40 cm × 28 cm のまま残ります。腕の関節は最大約 1.2 rad 動いて戻ります。

## まだ入れていないもの

- タオルを掴む、折る
- 言語指示と方策学習
- FR3 Duo
