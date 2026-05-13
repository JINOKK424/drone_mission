from setuptools import find_packages, setup

package_name = 'mission_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/bridge.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='scml',
    maintainer_email='scml@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'aruco_detector = mission_pkg.aruco_detector_node:main',
            'line_tracer = mission_pkg.line_tracer_node:main',
            'mission_manager = mission_pkg.mission_manager_node:main',
        ],
    },
)
