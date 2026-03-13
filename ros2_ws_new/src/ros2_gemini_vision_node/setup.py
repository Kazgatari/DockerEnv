from setuptools import setup, find_packages

package_name = 'ros2_gemini_vision_node'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    author='Vision System',
    author_email='user@example.com',
    maintainer='Vision System',
    maintainer_email='user@example.com',
    description='ROS2 node for Gemini Vision object detection with SAM3 segmentation',
    license='Apache 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'gemini_vision_node = ros2_gemini_vision_node.main:main',
        ],
    },
)
