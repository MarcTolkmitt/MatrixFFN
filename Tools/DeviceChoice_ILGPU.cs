/* ====================================================================
   Licensed to the Apache Software Foundation (ASF) under one or more
   contributor license agreements.  See the NOTICE file distributed with
   this work for Additional information regarding copyright ownership.
   The ASF licenses this file to You under the Apache License, Version 2.0
   (the "License"); you may not use this file except in compliance with
   the License.  You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Runtime.OpenCL;
using ILGPU;
using System;
using System.Collections.Generic;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// kind of device for the ILGPU classes
    /// </summary>
    public enum DeviceKind
    {
        /// <summary>
        /// first GPU that can calculate in 'double', else the CPU
        /// </summary>
        Auto = 0,
        /// <summary>
        /// only a GPU that can calculate in 'double', else an exception
        /// </summary>
        GPU = 1,
        /// <summary>
        /// the CPU ( ILGPU 'CPUAccelerator', runs everywhere, slow )
        /// </summary>
        CPU = 2

    }   // end: enum DeviceKind

    /// <summary>
    /// The choice of the device for all ILGPU classes ( 'MatrixILGPU',
    /// 'Double_ILGPU', 'Integer_ILGPU', 'String_ILGPU', 'FFN_ILGPU' ).
    /// They share one 'Accelerator', so the choice is set once with
    /// 'MatrixILGPU.deviceChoice' before the first ILGPU object.
    /// <para>All these classes calculate in 'double': a GPU without
    /// 'double' ( OpenCL 'Float64' false, e.g. some Intel graphics ) is
    /// never chosen, because building the kernels would fail there.</para>
    /// <para>Default ( new DeviceChoice_ILGPU( ) ): 'Auto', first GPU.</para>
    /// </summary>
    public struct DeviceChoice_ILGPU
    {
        /// <summary>
        /// created on: 17.12.26
        /// last edit: 17.12.26
        /// </summary>
        public static readonly Version version = new("0.1");

        /// <summary>
        /// kind of device: Auto, GPU or CPU
        /// </summary>
        public DeviceKind kind;
        /// <summary>
        /// number among the GPUs that can calculate in 'double'
        /// ( 0 = the first, CUDA before OpenCL ); for 'Auto' and 'GPU'
        /// </summary>
        public int gpuNumber;

        /// <summary>
        /// constructor with the kind and the number of the GPU
        /// </summary>
        /// <param name="inKind">Auto, GPU or CPU</param>
        /// <param name="inGpuNumber">number among the GPUs with 'double', 0 = first</param>
        public DeviceChoice_ILGPU( DeviceKind inKind, int inGpuNumber = 0 )
        {
            kind = inKind;
            gpuNumber = inGpuNumber;

        }   // end: DeviceChoice_ILGPU ( constructor )

        /// <summary>
        /// Can the device calculate in 'double'? CUDA and the CPU always,
        /// OpenCL only with 'Float64'.
        /// </summary>
        /// <param name="dev">the device</param>
        /// <returns>true for 'double'</returns>
        public static bool HasFloat64( Device dev )
        {
            if ( dev is CLDevice clDevice )
                return ( clDevice.Capabilities.Float64 );
            return ( true );

        }   // end: HasFloat64

        /// <summary>
        /// all GPUs of the context that can calculate in 'double', CUDA before OpenCL
        /// </summary>
        /// <param name="context">the ILGPU 'Context'</param>
        /// <returns>list of the GPUs</returns>
        public static List<Device> GpusWithFloat64( Context context )
        {
            List<Device> gpus = new List<Device>( );
            foreach ( AcceleratorType type in new[ ] { AcceleratorType.Cuda, AcceleratorType.OpenCL } )
            {   // CUDA first, like 'GetPreferredDevice'
                foreach ( Device dev in context.Devices )
                    if ( ( dev.AcceleratorType == type ) && HasFloat64( dev ) )
                        gpus.Add( dev );

            }   // end: CUDA first, like 'GetPreferredDevice'
            return ( gpus );

        }   // end: GpusWithFloat64

        /// <summary>
        /// Chooses the device after 'kind' and 'gpuNumber'.
        /// </summary>
        /// <param name="context">the ILGPU 'Context'</param>
        /// <returns>the chosen 'Device'</returns>
        /// <exception cref="InvalidOperationException">no fitting device</exception>
        public Device ChooseDevice( Context context )
        {
            if ( kind == DeviceKind.CPU )
                return ( context.GetDevice<CPUDevice>( 0 ) );
            List<Device> gpus = GpusWithFloat64( context );
            if ( ( gpuNumber >= 0 ) && ( gpuNumber < gpus.Count ) )
                return ( gpus[ gpuNumber ] );
            if ( ( kind == DeviceKind.Auto ) && ( gpuNumber == 0 ) )
                return ( context.GetDevice<CPUDevice>( 0 ) );
            throw new InvalidOperationException(
                $"DeviceChoice_ILGPU.ChooseDevice: no GPU number {gpuNumber} that can calculate in 'double', "
                + $"found {gpus.Count}; choose 'DeviceKind.CPU' or another number" );

        }   // end: ChooseDevice

    }   // end: struct DeviceChoice_ILGPU

}   // end: namespace MatrixFFN.Tools
