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
using ILGPU;
using ILGPU.Algorithms;
using System;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// A single number ( 'double' ) with a CPU-side and a GPU-side.
    /// Twin to 'MatrixILGPU' for one value: a kernel can give back
    /// a result only into memory on the GPU, so a sum like in
    /// 'MatrixILGPU.MS_Sum' needs such a number.
    /// <para>Like with 'MatrixILGPU' you have to synchronize
    /// the CPU-side to your convenience.</para>
    /// <para>It uses the 'Context', 'Device' and 'Accelerator' shared
    /// with 'MatrixILGPU'.</para>
    /// </summary>
    public class Double_ILGPU : IDisposable
    {
        /// <summary>
        /// created on: 16.12.26 ( as 'Zahl_ILGPU' )
        /// last edit: 17.12.26
        /// </summary>
        public Version version = new("0.1.4");

        /// <summary>
        /// ILGPU: highest level is the 'Context' ( GPU [ 0, ... ] )
        /// </summary>
        Context context;
        /// <summary>
        /// ILGPU: 'Context' is dependent of the 'Device' ( GPU, Emulation )
        /// </summary>
        Device device;
        /// <summary>
        /// ILGPU: working process on the device
        /// </summary>
        Accelerator accelerator;

        /// <summary>
        /// the number on the CPU-side
        /// </summary>
        public double value;
        /// <summary>
        /// ILGPU: the GPU-side of 'value' ( one element )
        /// </summary>
        MemoryBuffer1D<double, Stride1D.Dense> valueIl;
        /// <summary>
        /// 'Dispose' was called: the GPU-side is freed
        /// </summary>
        bool isDisposed;

        // -----------------------------------        the constructors

        /// <summary>
        /// parameterless constructor, the number is 0
        /// </summary>
        public Double_ILGPU( )
        {
            // ILGPU: the engine shared with 'MatrixILGPU' ( the 'Accelerator' of 'deviceChoice', 17.12.26 )
            accelerator = MatrixILGPU.DefaultAccelerator( );
            context = accelerator.Context;
            device = accelerator.Device;

            value = 0;
            // creation of the data object on the GPU
            valueIl = accelerator.Allocate1D<double>( 1 );
            SynchronizeGPU( );

        }   // end: Double_ILGPU ( constructor )

        /// <summary>
        /// constructor with a starting value
        /// </summary>
        /// <param name="inValue">the number</param>
        /// <param name="onAccelerator">the device ( 'MatrixILGPU.GetAccelerator' ), null: the one of 'MatrixILGPU.deviceChoice'</param>
        public Double_ILGPU( double inValue, Accelerator? onAccelerator = null )
        {
            // ILGPU: the engine shared with 'MatrixILGPU' ( the given 'Accelerator' or the one of 'deviceChoice', 17.12.26 )
            accelerator = onAccelerator ?? MatrixILGPU.DefaultAccelerator( );
            context = accelerator.Context;
            device = accelerator.Device;

            value = inValue;
            // creation of the data object on the GPU
            valueIl = accelerator.Allocate1D<double>( 1 );
            SynchronizeGPU( );

        }   // end: Double_ILGPU ( constructor )

        // ---------------------------------------      GPU-side for the kernels

        /// <summary>
        /// ILGPU: the 'Accelerator' this number is on ( 17.12.26 )
        /// </summary>
        public Accelerator acceleratorUsed
        {
            get { return ( accelerator ); }

        }   // end: acceleratorUsed

        /// <summary>
        /// ILGPU: the GPU-side as parameter for a kernel
        /// </summary>
        internal ArrayView1D<double, Stride1D.Dense> View
        {
            get
            {
                ObjectDisposedException.ThrowIf( isDisposed, this );
                return ( valueIl.View );
            }

        }   // end: View

        // ---------------------------------------      Synchronize's

        /// <summary>
        /// For the speed you have to synchronize manually:
        /// GPU-side to the CPU-side.
        /// </summary>
        public void SynchronizeCPU( )
        {
            ObjectDisposedException.ThrowIf( isDisposed, this );
            double[ ] temp = new double[ 1 ];
            valueIl.View.CopyToCPU( temp );
            value = temp[ 0 ];

        }   // end: SynchronizeCPU

        /// <summary>
        /// For the speed you have to synchronize manually:
        /// CPU-side to the GPU-side.
        /// </summary>
        public void SynchronizeGPU( )
        {
            ObjectDisposedException.ThrowIf( isDisposed, this );
            valueIl.View.CopyFromCPU( new double[ ] { value } );

        }   // end: SynchronizeGPU

        // ---------------------------------------      Dispose

        /// <summary>
        /// Frees the GPU-side. Afterwards only 'value' may be used.
        /// The shared 'Accelerator' stays. A second call does nothing.
        /// </summary>
        public void Dispose( )
        {
            if ( isDisposed )
                return;
            isDisposed = true;
            valueIl.Dispose( );

        }   // end: Dispose

    }   // end: class Double_ILGPU

}   // end: namespace MatrixFFN.Tools
