# genesis_siim

布やタオルなど、変形する物体のシミュレーションを置く場所です。

MuJoCo 側（[mujoco_sim](https://github.com/onishu/mujoco_sim)）で Franka Research 3 の単腕が動くまで、こちらには環境を作りません。単腕の動作確認が終わってから、同じ構成で着手します。

- ロボットは Franka Research 3 の単腕。双腕はそのあと。
- グリッパは Robotiq 2F-85。
- カメラはロボット左右の俯瞰 2 台と、手首のハンドカメラ 1 台。
- 最初の目標は、言語指示なしでシミュレーション上の腕が動くこと。MuJoCo 側でここまで済んでいる。
