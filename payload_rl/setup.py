from setuptools import setup

package_name = 'payload_rl'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', [
            'config/sac_stationary_config.yaml',
            'config/foxglove_layout.json',
            'config/zed_override.yaml',
        ]),
        ('share/' + package_name + '/launch', [
            'launch/sac_stationary.launch.py',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='v60',
    maintainer_email='v60@greenhouse.local',
    description='Stationary payload calibration via SAC + BO (bandit, marker-based)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sac_calibrator = payload_rl.sac_calibrator:main',
            'train = payload_rl.train:main',
            'analyze_eval = payload_rl.analyze_eval:main',
            'marker_monitor = payload_rl.marker_monitor:main',
            'set_melon_load = payload_rl.set_melon_load:main',
        ],
    },
)
