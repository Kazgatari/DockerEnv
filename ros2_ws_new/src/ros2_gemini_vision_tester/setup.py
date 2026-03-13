from setuptools import find_packages, setup

package_name = 'ros2_gemini_vision_tester'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/templates', ['ros2_gemini_vision_tester/templates/index.html']),
        (
            'share/' + package_name + '/static',
            [
                'ros2_gemini_vision_tester/static/style.css',
                'ros2_gemini_vision_tester/static/app.js',
            ],
        ),
    ],
    install_requires=['setuptools', 'flask', 'numpy', 'opencv-python-headless', 'pillow'],
    zip_safe=True,
    author='Vision System',
    author_email='user@example.com',
    maintainer='Vision System',
    maintainer_email='user@example.com',
    description='Web-based ROS2 visual testing tool for Gemini Vision pipeline',
    license='Apache 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'gemini_vision_tester = ros2_gemini_vision_tester.app:main',
        ],
    },
)
